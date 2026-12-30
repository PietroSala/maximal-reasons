//! The small instances, with the maximal reasons that exhaustive enumeration gives.
//!
//! Every instance is run in the three orders. A run stops with an error if it breaks one of the
//! checks of `docs/SPEC.md`, section 7, or the guard; here it must also end with the known
//! answer, and what the paper says of all the runs of an instance is tested on them.

mod common;

use common::{answers, instances, maximal_boxes, nodes, Cells, BUDGET, FAMILIES, ORDERS};
use maximal_reasons::model::Model;
use maximal_reasons::oracle::Enumerate;
use maximal_reasons::output::run_line;
use maximal_reasons::tableau::{run, Kind, Options, Order, Outcome, Rule, Step};

fn traced(model: &Model, order: Order, memory: bool) -> (Outcome, Vec<Step>) {
    common::traced(model, &mut Enumerate, order, memory)
}

/// The bound of the theorem of termination on the nodes of a tableau.
fn most_nodes(m: usize) -> usize {
    if m == 0 {
        1
    } else {
        3 * (1usize << (m - 1)) - 1
    }
}

#[test]
fn every_run_ends_with_the_known_answer() {
    let mut runs = 0;
    for family in FAMILIES {
        let answers = answers(family);
        for model in instances(family) {
            let m = model.threshold_count();
            let mut all_nodes = Vec::new();
            for order in ORDERS {
                let (outcome, steps) = traced(&model, order, true);
                runs += 1;
                assert!(outcome.ended, "{}", model.id);
                assert_eq!(maximal_boxes(&outcome), answers[&model.id], "{} {order:?}", model.id);

                // Every node is decided with at most one question, and the tableau is within
                // the bound on its nodes.
                assert_eq!(outcome.nodes, steps.len());
                assert!(
                    outcome.questions <= outcome.nodes && outcome.nodes <= most_nodes(m),
                    "{}",
                    model.id
                );
                // The leaves closed with a reason: at least the maximal reasons, and at most
                // 2MN nodes for N of them.
                let n = outcome.closed_with_reason;
                assert!(n >= outcome.maximal.len(), "{}", model.id);
                assert!(
                    m == 0 || (outcome.nodes <= 2 * m * n && outcome.questions <= 2 * m * n),
                    "{}",
                    model.id
                );
                // When the run has ended every maximal reason has its three nodes, in this order.
                for reason in &outcome.maximal {
                    let (closed, certified) = (reason.closed.unwrap(), reason.certified.unwrap());
                    assert!(
                        1 <= reason.found
                            && reason.found <= closed
                            && closed <= certified
                            && certified <= outcome.nodes
                    );
                }
                all_nodes.push(nodes(&steps));
            }
            // The answers of the oracle depend only on the box: the three runs of an instance
            // decide the same nodes, in three orders.
            assert!(all_nodes[0] == all_nodes[1] && all_nodes[0] == all_nodes[2], "{}", model.id);
        }
    }
    assert_eq!(runs, 3 * 5429);
}

#[test]
fn the_three_nodes_of_a_maximal_reason_are_read_off_the_nodes_of_the_run() {
    // The run keeps, for every maximal box found, one open leaf whose outer box contains it. Here
    // the three nodes are computed again from the nodes of the run alone.
    for family in FAMILIES {
        for model in instances(family) {
            for order in ORDERS {
                let (outcome, steps) = traced(&model, order, true);
                for reason in &outcome.maximal {
                    let closes = |s: &Step| s.rule == Rule::Reason && s.outer == reason.cells;
                    // A box is found when it enters the history: as the outer box of a leaf
                    // closed with a reason, or as the inner box of a commitment child that is split.
                    let enters = |s: &Step| {
                        closes(s)
                            || (s.kind == Kind::Commitment
                                && s.rule == Rule::Split
                                && s.inner == reason.cells)
                    };
                    let found = steps.iter().position(enters).unwrap() + 1;
                    let closed = steps.iter().position(closes).unwrap() + 1;
                    // The lemma on the exact moment: a maximal reason is certified exactly when
                    // every node whose outer box contains it is decided.
                    let certified =
                        steps.iter().rposition(|s| reason.cells.lies_in(&s.outer)).unwrap() + 1;
                    assert_eq!(
                        (reason.found, reason.closed, reason.certified),
                        (found, Some(closed), Some(certified)),
                        "{} {order:?}",
                        model.id
                    );
                }
            }
        }
    }
}

#[test]
fn the_memory_spares_questions_and_changes_nothing_else() {
    for family in FAMILIES {
        for model in instances(family) {
            for order in ORDERS {
                let (with, steps_with) = traced(&model, order, true);
                let (without, steps_without) = traced(&model, order, false);
                assert!(with.questions <= without.questions, "{}", model.id);
                assert_eq!(steps_with.len(), steps_without.len(), "{}", model.id);
                for (a, b) in steps_with.iter().zip(&steps_without) {
                    // The same node, the same rule, the same children; only the question may be spared.
                    let same = a.kind == b.kind
                        && a.inner == b.inner
                        && a.outer == b.outer
                        && a.rule == b.rule
                        && (b.asked || !a.asked)
                        && format!("{:?}", a.split) == format!("{:?}", b.split);
                    assert!(same, "{} {order:?}", model.id);
                }
                let nodes = |o: &Outcome| {
                    o.maximal.iter().map(|m| (m.found, m.closed, m.certified)).collect::<Vec<_>>()
                };
                assert_eq!(nodes(&with), nodes(&without), "{}", model.id);
            }
        }
    }
}

#[test]
fn two_runs_give_the_same_bytes() {
    for family in ["fixed", "g2-proper"] {
        for model in instances(family) {
            for order in ORDERS {
                let options = Options { order, memory: true, budget: BUDGET };
                let lines: Vec<String> = (0..2)
                    .map(|_| {
                        run_line(
                            &model,
                            "enumerate",
                            &options,
                            &run(&model, &mut Enumerate, &options, None).unwrap(),
                        )
                    })
                    .collect();
                assert_eq!(lines[0], lines[1]);
            }
        }
    }
}

#[test]
fn the_stumps_have_as_many_maximal_reasons_as_the_binomial_says() {
    // m features with one threshold each, and one stump for each. The sample of class A is
    // below every threshold, and its maximal reasons keep ceil(m/2) features; the sample of
    // class B is above, and they keep floor(m/2) + 1.
    let binomial = |n: usize, k: usize| (0..k).fold(1usize, |b, i| b * (n - i) / (i + 1));
    let options = Options { order: Order::Commitment, memory: true, budget: BUDGET };
    for model in instances("stumps") {
        let m = model.threshold_count();
        let kept = if model.class == 0 { m.div_ceil(2) } else { m / 2 + 1 };
        let outcome = run(&model, &mut Enumerate, &options, None).unwrap();
        assert_eq!(outcome.maximal.len(), binomial(m, kept), "{}", model.id);
        for reason in &outcome.maximal {
            assert_eq!(m - reason.cells.crossings(), kept, "{}", model.id);
        }
    }
}

#[test]
fn a_run_stopped_by_the_budget_certifies_only_maximal_reasons() {
    let answers = answers("stumps");
    for model in instances("stumps") {
        for order in ORDERS {
            for budget in [1, 7, 50, 400] {
                let options = Options { order, memory: true, budget };
                let outcome = run(&model, &mut Enumerate, &options, None).unwrap();
                assert!(outcome.nodes <= budget && (outcome.ended || outcome.nodes == budget));
                let certified = outcome.maximal.iter().filter(|m| m.certified.is_some());
                for reason in certified {
                    let cells: Cells = reason
                        .cells
                        .lo
                        .iter()
                        .copied()
                        .zip(reason.cells.hi.iter().copied())
                        .collect();
                    assert!(answers[&model.id].contains(&cells), "{} {order:?} {budget}", model.id);
                }
                // The marks of the progress are after 1, 2, 5, 10, 20, 50, ... nodes.
                let marks: Vec<usize> = outcome.progress.iter().map(|p| p.0).collect();
                let expected: Vec<usize> = [1, 2, 5, 10, 20, 50, 100, 200]
                    .into_iter()
                    .filter(|&n| n <= outcome.nodes)
                    .collect();
                assert_eq!(marks, expected);
            }
        }
    }
}

#[test]
fn the_progress_counts_the_maximal_boxes_of_the_history() {
    // After the last node of a run that is a mark of the progress: the boxes that the run gives
    // as the maximal boxes of its history, and those of them that are certified. A box of the
    // history that a larger one contains is not counted.
    let mut marks = 0;
    for family in FAMILIES {
        for model in instances(family) {
            for order in ORDERS {
                for budget in [2, 5, 10, 20, 50, 100, 1000] {
                    let options = Options { order, memory: true, budget };
                    let outcome = run(&model, &mut Enumerate, &options, None).unwrap();
                    if outcome.nodes == budget {
                        let certified =
                            outcome.maximal.iter().filter(|m| m.certified.is_some()).count();
                        assert_eq!(
                            outcome.progress.last(),
                            Some(&(budget, outcome.maximal.len(), certified)),
                            "{} {order:?}",
                            model.id
                        );
                        marks += 1;
                    }
                }
            }
        }
    }
    assert!(marks > 5_000);
}

#[test]
fn with_the_commitment_child_first_no_delay_is_above_the_bound() {
    // The proposition on the delay of a certificate, read off the runs: a maximal reason is
    // certified at the node that closes with it, at most 2M - 2 nodes after the node that
    // found it. The run checks it too, and stops if it fails.
    let options = Options { order: Order::Commitment, memory: true, budget: BUDGET };
    let mut largest = (0, 0, String::new());
    let mut delayed = 0;
    for family in FAMILIES {
        for model in instances(family) {
            let m = model.threshold_count();
            let outcome = run(&model, &mut Enumerate, &options, None).unwrap();
            for reason in &outcome.maximal {
                assert_eq!(reason.certified, reason.closed, "{}", model.id);
                let delay = reason.certified.unwrap() - reason.found;
                assert!(m == 0 || delay <= 2 * m - 2, "{}", model.id);
                delayed += usize::from(delay > 0);
                if delay > largest.0 {
                    largest = (delay, m, model.id.clone());
                }
            }
        }
    }
    // Most of the 32,466 maximal reasons are found and certified at the same node; the largest
    // delay is 15 nodes, on the stumps of 14 features.
    assert_eq!((delayed, largest), (14_646, (15, 14, "stumps-14-B".to_string())));
}
