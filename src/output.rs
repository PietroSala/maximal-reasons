//! The output of a run: one JSON object on one line (`docs/SPEC.md`, section 6). A run is a
//! function of its input, so two runs give the same bytes; the time goes elsewhere.

use crate::json::quote;
use crate::model::{CellBox, Model};
use crate::tableau::{seed, Kind, Options, Order, Outcome, Rule, Step};

pub fn order_name(order: Order) -> &'static str {
    match order {
        Order::Commitment => "commitment",
        Order::Renunciation => "renunciation",
        Order::Drawn => "drawn",
    }
}

/// A box, as the interval of cells of each feature.
fn cells(b: &CellBox) -> String {
    let intervals: Vec<String> =
        (0..b.lo.len()).map(|f| format!("[{},{}]", b.lo[f], b.hi[f])).collect();
    format!("[{}]", intervals.join(","))
}

fn node(n: Option<usize>) -> String {
    n.map_or("null".to_string(), |n| n.to_string())
}

/// The line of a run.
pub fn run_line(model: &Model, oracle: &str, options: &Options, outcome: &Outcome) -> String {
    let mut line = format!(
        "{{\"instance\":{},\"order\":\"{}\",\"oracle\":\"{}\",\"memory\":{},\"budget\":{}",
        quote(&model.id),
        order_name(options.order),
        oracle,
        options.memory,
        options.budget
    );
    if options.order == Order::Drawn {
        line += &format!(",\"seed\":\"{:016x}\"", seed(&model.id));
    }
    line += &format!(
        ",\"M\":{},\"ended\":{},\"nodes\":{},\"questions\":{},\"closed_with_reason\":{}",
        model.threshold_count(),
        outcome.ended,
        outcome.nodes,
        outcome.questions,
        outcome.closed_with_reason
    );
    let maximal: Vec<String> = outcome
        .maximal
        .iter()
        .map(|m| {
            // the answer of the exact test, for a box that is not certified
            let exact = m.exact.map_or(String::new(), |maximal| format!(",\"exact\":{maximal}"));
            format!(
                "{{\"box\":{},\"found\":{},\"closed\":{},\"certified\":{}{exact}}}",
                cells(&m.cells),
                m.found,
                node(m.closed),
                node(m.certified)
            )
        })
        .collect();
    line += &format!(",\"maximal\":[{}]", maximal.join(","));
    if !outcome.ended {
        let marks: Vec<String> = outcome
            .progress
            .iter()
            .map(|(n, found, certified)| format!("[{n},{found},{certified}]"))
            .collect();
        line += &format!(",\"progress\":[{}]", marks.join(","));
    }
    if let Some(questions) = outcome.exact_questions {
        line += &format!(",\"exact_questions\":{questions}");
    }
    line + "}"
}

/// The line of one node of the trace of a run.
pub fn step_line(model: &Model, number: usize, step: &Step) -> String {
    let kind = match step.kind {
        Kind::Root => "root",
        Kind::Commitment => "commitment",
        Kind::Renunciation => "renunciation",
    };
    let rule = match step.rule {
        Rule::Reason => "reason",
        Rule::Empty => "empty",
        Rule::Split => "split",
    };
    let mut line = format!(
        "{{\"instance\":{},\"node\":{},\"kind\":\"{}\",\"inner\":{},\"outer\":{},\"asked\":{},\"rule\":\"{}\"",
        quote(&model.id),
        number,
        kind,
        cells(&step.inner),
        cells(&step.outer),
        step.asked,
        rule
    );
    if let Some(split) = &step.split {
        let leaves: Vec<String> = split.counterexample.iter().map(|n| n.to_string()).collect();
        line += &format!(
            ",\"counterexample\":[{}],\"feature\":{},\"threshold\":{},\"commitment_child\":{}",
            leaves.join(","),
            split.feature,
            split.q,
            split.commitment_child
        );
    }
    line + "}"
}
