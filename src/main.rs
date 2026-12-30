//! The command line: one run for each instance of the files given, one line of output for each.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::time::Instant;

use maximal_reasons::json::quote;
use maximal_reasons::model::Model;
use maximal_reasons::oracle::{Branch, Enumerate, Oracle};
use maximal_reasons::output::{order_name, run_line, step_line};
use maximal_reasons::tableau::{exact_test, run, Options, Order};

const USAGE: &str = "usage: maximal-reasons [options] FILE...

Each FILE holds one instance on each line (docs/SPEC.md, section 1). Every instance is run once,
and the run is written as one line of JSON. A run that stops at its budget is followed by the
exact test of the boxes that it has found and not certified.

  --order commitment|renunciation|drawn   the child decided first at a split (default: commitment)
  --oracle enumerate|branch               the oracle (default: enumerate)
  --limit N|none                          the states that the search of the oracle `branch` visits
                                          for a class before it is helped by a better bound
                                          (default: 100; none: never); no answer depends on it
  --wait N|none                           the states that this search visits inside a state before
                                          the state is searched by halves (default: 10000; none:
                                          never); no answer depends on it
  --memory on|off                         the memory and its two tests (default: on)
  --budget N                              stop a run after N nodes (default: 100000)
  --out FILE                              the runs (default: the standard output)
  --times FILE                            the time of each run, in seconds
  --trace FILE                            one line for each node decided";

fn main() {
    if let Err(message) = command(std::env::args().skip(1).collect()) {
        eprintln!("maximal-reasons: {message}");
        std::process::exit(1);
    }
}

fn command(args: Vec<String>) -> Result<(), String> {
    let mut options = Options { order: Order::Commitment, memory: true, budget: 100_000 };
    let mut oracle_name = "enumerate".to_string();
    let (mut limit, mut wait) = (Some(Branch::LIMIT), Some(Branch::WAIT));
    let (mut out, mut times, mut trace) = (None, None, None);
    let mut files = Vec::new();
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        if !arg.starts_with("--") {
            files.push(arg);
            continue;
        }
        if arg == "--help" {
            println!("{USAGE}");
            return Ok(());
        }
        let value = args.next().ok_or(format!("{arg} needs a value\n{USAGE}"))?;
        match arg.as_str() {
            "--order" => {
                options.order = match value.as_str() {
                    "commitment" => Order::Commitment,
                    "renunciation" => Order::Renunciation,
                    "drawn" => Order::Drawn,
                    _ => return Err(format!("unknown order {value}")),
                }
            }
            "--oracle" => oracle_name = value,
            "--limit" | "--wait" => {
                let states = match value.as_str() {
                    "none" => None,
                    _ => Some(value.parse().map_err(|_| format!("{arg} {value}"))?),
                };
                *(if arg == "--limit" { &mut limit } else { &mut wait }) = states;
            }
            "--memory" => {
                options.memory = match value.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => return Err(format!("--memory is on or off, not {value}")),
                }
            }
            "--budget" => {
                options.budget = value.parse().map_err(|_| format!("--budget {value}"))?
            }
            "--out" => out = Some(value),
            "--times" => times = Some(value),
            "--trace" => trace = Some(value),
            _ => return Err(format!("unknown option {arg}\n{USAGE}")),
        }
    }
    if files.is_empty() {
        return Err(USAGE.to_string());
    }
    let mut enumerate = Enumerate;
    let mut branch = Branch::with_limit(limit).with_wait(wait);
    let by_branch = match oracle_name.as_str() {
        "enumerate" => false,
        "branch" => true,
        _ => return Err(format!("unknown oracle {oracle_name}")),
    };

    let create =
        |path: &String| File::create(path).map(BufWriter::new).map_err(|e| format!("{path}: {e}"));
    let mut out: Box<dyn Write> = match &out {
        Some(path) => Box::new(create(path)?),
        None => Box::new(BufWriter::new(std::io::stdout())),
    };
    let mut times = times.as_ref().map(create).transpose()?;
    let mut trace = trace.as_ref().map(create).transpose()?;
    let written = |e: std::io::Error| format!("writing: {e}");

    for path in &files {
        let file = File::open(path).map_err(|e| format!("{path}: {e}"))?;
        for line in BufReader::new(file).lines() {
            let line = line.map_err(|e| format!("{path}: {e}"))?;
            if line.trim().is_empty() {
                continue;
            }
            let model = Model::parse(&line).map_err(|e| format!("{path}: {e}"))?;
            let mut steps = Vec::new();
            let past_limit = branch.limited;
            let oracle: &mut dyn Oracle = if by_branch { &mut branch } else { &mut enumerate };
            let failed =
                |e| format!("instance {}, order {}: {e}", model.id, order_name(options.order));
            let start = Instant::now();
            let mut outcome = run(&model, oracle, &options, trace.is_some().then_some(&mut steps))
                .map_err(failed)?;
            let elapsed = start.elapsed();
            if !outcome.ended {
                exact_test(&model, oracle, &mut outcome).map_err(failed)?;
            }
            let tested = start.elapsed() - elapsed;
            writeln!(out, "{}", run_line(&model, &oracle_name, &options, &outcome))
                .map_err(written)?;
            if let Some(times) = times.as_mut() {
                // the time of the run and, apart, that of the exact test after it; and, for both
                // together, the questions with a search that went past its limit
                writeln!(
                    times,
                    "{{\"instance\":{},\"order\":\"{}\",\"oracle\":\"{}\",\"seconds\":{:.6},\
                     \"exact_test_seconds\":{:.6},\"past_limit\":{}}}",
                    quote(&model.id),
                    order_name(options.order),
                    oracle_name,
                    elapsed.as_secs_f64(),
                    tested.as_secs_f64(),
                    branch.limited - past_limit
                )
                .map_err(written)?;
            }
            if let Some(trace) = trace.as_mut() {
                for (i, step) in steps.iter().enumerate() {
                    writeln!(trace, "{}", step_line(&model, i + 1, step)).map_err(written)?;
                }
            }
        }
    }
    out.flush().map_err(written)?;
    for file in [times.as_mut(), trace.as_mut()].into_iter().flatten() {
        file.flush().map_err(written)?;
    }
    Ok(())
}
