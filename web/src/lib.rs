//! The program in a page of the browser: one run, that is asked for some nodes at a time and tells
//! what they have changed. `web/worker.js` calls these functions, and reads what they leave in the
//! memory of the program. An instance of this module makes one run.

use std::cell::RefCell;

use maximal_reasons::model::{CellBox, Model};
use maximal_reasons::oracle::{Branch, Enumerate, Oracle};
use maximal_reasons::output::run_line;
use maximal_reasons::tableau::{exact_test, Change, Options, Order, Run};

struct Session {
    model: &'static Model,
    order: Order,
    oracle: Box<dyn Oracle>,
    oracle_name: &'static str,
    /// The run, until its end or its stop.
    run: Option<Run<'static>>,
    /// The boxes that the page has: for each place of the history, their number from 0.
    number: Vec<u32>,
    boxes: u32,
}

/// What a call leaves for the page. A box is an interval of cells for each feature, all of them in
/// one list; a pair is the number of a box and a node.
#[derive(Default)]
struct Told {
    /// For each node decided: 1 if the oracle was asked.
    asked: Vec<u8>,
    /// For each new box: the node that found it, and its cells.
    found: Vec<u32>,
    cells: Vec<u16>,
    replaced: Vec<u32>,
    certified: Vec<u32>,
}

thread_local! {
    static SESSION: RefCell<Option<Session>> = const { RefCell::new(None) };
    static TOLD: RefCell<Told> = RefCell::default();
    /// The instance, on the way in; a message or the line of the run, on the way out.
    static TEXT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// What `start` and `decide` answer.
const FAILED: u32 = 0;
const OPEN: u32 = 1;
const ENDED: u32 = 2;

fn fail(message: String) -> u32 {
    TEXT.set(message.into_bytes());
    FAILED
}

/// Makes room for the text of an instance, and says where the page must write it.
#[no_mangle]
pub extern "C" fn room(length: usize) -> *mut u8 {
    TEXT.with_borrow_mut(|text| {
        *text = vec![0; length];
        text.as_mut_ptr()
    })
}

/// Reads the instance and opens its run. `order` is 0, 1 or 2: the commitment child first, the
/// renunciation child, a drawn one. `oracle` is 0 for `enumerate` and 1 for `branch`.
#[no_mangle]
pub extern "C" fn start(order: u32, oracle: u32) -> u32 {
    std::panic::set_hook(Box::new(|panic| {
        fail(panic.to_string());
    }));
    let read = String::from_utf8(TEXT.take())
        .map_err(|_| "the instance is not a text".to_string())
        .and_then(|text| Model::parse(&text));
    let model: &'static Model = match read {
        Ok(model) => Box::leak(Box::new(model)),
        Err(message) => return fail(message),
    };
    let order = [Order::Commitment, Order::Renunciation, Order::Drawn][order as usize];
    let (oracle, oracle_name): (Box<dyn Oracle>, _) = match oracle {
        0 => (Box::new(Enumerate), "enumerate"),
        _ => (Box::new(Branch::with_limit(Some(Branch::LIMIT))), "branch"),
    };
    let options = Box::leak(Box::new(Options { order, memory: true, budget: usize::MAX }));
    let mut run = Run::new(model, options);
    run.changes = Some(Vec::new());
    SESSION.set(Some(Session {
        model,
        order,
        oracle,
        oracle_name,
        run: Some(run),
        number: Vec::new(),
        boxes: 0,
    }));
    OPEN
}

/// The number of the features, the class of the sample and the number of the thresholds.
#[no_mangle]
pub extern "C" fn fact(which: u32) -> usize {
    SESSION.with_borrow(|session| {
        let model = session.as_ref().expect("a run").model;
        match which {
            0 => model.thresholds.len(),
            1 => model.class,
            _ => model.threshold_count(),
        }
    })
}

/// Decides at most `nodes` nodes, and leaves in `Told` what they have changed.
#[no_mangle]
pub extern "C" fn decide(nodes: usize) -> u32 {
    SESSION.with_borrow_mut(|session| {
        TOLD.with_borrow_mut(|told| {
            let Session { oracle, run, number, boxes, .. } = session.as_mut().expect("a run");
            let run = run.as_mut().expect("a run that has not stopped");
            *told = Told::default();
            for _ in 0..nodes {
                let questions = run.questions;
                match run.decide(oracle.as_mut(), None) {
                    Err(message) => return fail(message),
                    Ok(false) => break,
                    Ok(true) => told.asked.push((run.questions - questions) as u8),
                }
                let changes = run.changes.as_mut().expect("a run that is followed");
                for (node, change) in changes.drain(..) {
                    let node = node as u32;
                    match change {
                        Change::Found(place, CellBox { lo, hi }) => {
                            number.resize(place + 1, u32::MAX);
                            number[place] = *boxes;
                            *boxes += 1;
                            told.found.push(node);
                            let ends = lo.iter().zip(&hi).flat_map(|(&a, &b)| [a as u16, b as u16]);
                            told.cells.extend(ends);
                        }
                        Change::Replaced(place) => told.replaced.extend([number[place], node]),
                        Change::Certified(place) => told.certified.extend([number[place], node]),
                    }
                }
            }
            if run.ended() {
                ENDED
            } else {
                OPEN
            }
        })
    })
}

/// Stops the run after the nodes that it has decided, or ends it, and writes its line as the
/// command line does: a run that stops is followed by the exact test.
#[no_mangle]
pub extern "C" fn line(budget: usize) -> u32 {
    SESSION.with_borrow_mut(|session| {
        let session = session.as_mut().expect("a run");
        let run = session.run.take().expect("a run that has not stopped");
        let options = Options { order: session.order, memory: true, budget };
        let written = run.end().and_then(|mut outcome| {
            if !outcome.ended {
                exact_test(session.model, session.oracle.as_mut(), &mut outcome)?;
            }
            Ok(run_line(session.model, session.oracle_name, &options, &outcome))
        });
        match written {
            Err(message) => fail(message),
            Ok(line) => {
                TEXT.set(line.into_bytes());
                ENDED
            }
        }
    })
}

/// Where a list of `Told`, or the text, is in the memory.
#[no_mangle]
pub extern "C" fn list(which: u32) -> *const u8 {
    TOLD.with_borrow(|told| match which {
        0 => told.asked.as_ptr(),
        1 => told.found.as_ptr().cast(),
        2 => told.cells.as_ptr().cast(),
        3 => told.replaced.as_ptr().cast(),
        4 => told.certified.as_ptr().cast(),
        _ => TEXT.with_borrow(|text| text.as_ptr()),
    })
}

/// How many numbers the list has, or how many bytes the text.
#[no_mangle]
pub extern "C" fn size(which: u32) -> usize {
    TOLD.with_borrow(|told| match which {
        0 => told.asked.len(),
        1 => told.found.len(),
        2 => told.cells.len(),
        3 => told.replaced.len(),
        4 => told.certified.len(),
        _ => TEXT.with_borrow(|text| text.len()),
    })
}
