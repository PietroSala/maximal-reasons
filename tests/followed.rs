//! A run that is followed node by node, as the page of `web/` does. What it tells of its boxes must
//! be, after every node, what the definitions give from the nodes decided.

mod common;

use std::collections::BTreeMap;

use common::{instances, trained, FAMILIES, ORDERS};
use maximal_reasons::model::{CellBox, Model};
use maximal_reasons::oracle::{Branch, Enumerate, Oracle};
use maximal_reasons::tableau::{run, Change, Kind, Options, Order, Rule, Run, Step};

/// The box that a node finds: the outer box of a leaf closed with a reason, the inner box of a
/// commitment child that is split.
fn found(step: &Step) -> Option<&CellBox> {
    match (step.rule, step.kind) {
        (Rule::Reason, _) => Some(&step.outer),
        (Rule::Split, Kind::Commitment) => Some(&step.inner),
        _ => None,
    }
}

/// Follows a run up to a number of nodes; gives whether it ended, and how many boxes were replaced.
fn follow(model: &Model, oracle: &mut dyn Oracle, order: Order, budget: usize) -> (bool, usize) {
    let at = format!("{} {order:?}", model.id);
    let options = Options { order, memory: true, budget };
    let mut followed = Run::new(model, &options);
    followed.changes = Some(Vec::new());
    let (mut steps, mut history, mut replaced) = (Vec::new(), Vec::<CellBox>::new(), 0);
    // what the run has told: by the place of a box in the history, the box and its two nodes
    let mut told = BTreeMap::<usize, (CellBox, usize, Option<usize>)>::new();
    while followed.nodes < budget && followed.decide(oracle, Some(&mut steps)).unwrap() {
        for (node, change) in followed.changes.as_mut().unwrap().drain(..) {
            assert_eq!(node, followed.nodes, "{at}");
            match change {
                Change::Found(place, cells) => {
                    assert!(told.insert(place, (cells, node, None)).is_none(), "{at}");
                }
                Change::Replaced(place) => {
                    assert_eq!(told.remove(&place).unwrap().2, None, "{at}: it was certified");
                    replaced += 1;
                }
                Change::Certified(place) => {
                    assert_eq!(told.get_mut(&place).unwrap().2.replace(node), None, "{at}");
                }
            }
        }
        // the history, by the definition, and its boxes that no other one strictly contains
        if let Some(b) = found(steps.last().unwrap()).filter(|b| !history.contains(b)) {
            history.push(b.clone());
        }
        let maximal: Vec<&CellBox> = history
            .iter()
            .filter(|b| !history.iter().any(|other| other != *b && b.lies_in(other)))
            .collect();
        let boxes: Vec<&CellBox> = told.values().map(|(cells, ..)| cells).collect();
        assert_eq!(boxes, maximal, "{at}: after {} nodes", followed.nodes);
    }

    let (nodes, questions, ended) = (followed.nodes, followed.questions, followed.ended());
    let outcome = followed.end().unwrap();
    let boxes = outcome.maximal.iter().map(|m| (m.cells.clone(), m.found, m.certified));
    assert!(told.into_values().eq(boxes), "{at}: the boxes at the end, and their nodes");
    assert_eq!((nodes, ended), (outcome.nodes, outcome.ended), "{at}");
    assert_eq!(questions, steps.iter().filter(|step| step.asked).count(), "{at}");
    (ended, replaced)
}

#[test]
fn on_the_small_instances() {
    let (mut ended, mut replaced) = (0, 0);
    for family in FAMILIES {
        for model in instances(family) {
            for order in ORDERS {
                let run = follow(&model, &mut Enumerate, order, 400);
                ended += usize::from(run.0);
                replaced += run.1;
            }
        }
    }
    println!("{ended} runs ended, {replaced} boxes replaced");
    assert!(ended > 16_000 && replaced > 5_000);
}

#[test]
fn on_trained_ensembles() {
    let ensembles = ["iris.soft.4.50", "pima.hard.3.20", "sonar.boosted.3.50", "vehicle.hard.5.20"];
    let (mut stopped, mut replaced) = (0, 0);
    for ensemble in ensembles {
        for model in trained(ensemble, 3) {
            for order in ORDERS {
                let run = follow(&model, &mut Branch::new(), order, 600);
                stopped += usize::from(!run.0);
                replaced += run.1;
            }
        }
    }
    println!("{stopped} runs stopped, {replaced} boxes replaced");
    assert!(stopped > 20 && replaced > 1_000);
}

/// A run stops at its budget, or ends before; one that ends just there has ended.
#[test]
fn a_run_that_ends_at_its_budget_has_ended() {
    let model = &instances("fixed")[0];
    for (budget, ended) in [(0, false), (5, false), (6, true), (7, true)] {
        let options = Options { order: Order::Commitment, memory: true, budget };
        let outcome = run(model, &mut Enumerate, &options, None).unwrap();
        assert_eq!((outcome.ended, outcome.nodes), (ended, budget.min(6)));
    }
}
