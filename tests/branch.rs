//! The oracle by branch and bound.
//!
//! On every box asked in the runs on the small instances it gives the verdict of the oracle by
//! enumeration, and its counterexamples are counterexamples. With it every one of these runs
//! ends with the known answer. On small forests drawn at random, with up to thirty classes and with
//! ties, its verdicts and the maximal reasons of its runs are those of a brute force over the
//! cell vectors, which shares no code with the program; so are the profiles of the boxes asked,
//! and the answers and the questions of the exact test after a run that stops.
//!
//! What helps the search changes no answer. In the last two of these tests every question is
//! asked five times, to the search alone, with the help from the first state, with what is kept of
//! the questions before, with the help after a few states, and with a search by halves after a few
//! states: the leaves returned must be the same (`common::Same`).

mod common;

use common::{
    answers, cell_box, cell_vectors, instances, maximal_boxes, nodes, traced, whole, Both, Cells,
    Draws, Forest, Leaves, Same, Spot, FAMILIES, ORDERS,
};
use maximal_reasons::oracle::{Enumerate, Oracle};

#[test]
fn the_two_oracles_agree_on_every_box_asked_on_the_small_instances() {
    // The answers are those of the oracle by enumeration: the runs are those of `small/`.
    let mut both = Both::default();
    let mut runs = 0;
    for family in FAMILIES {
        for model in instances(family) {
            for order in ORDERS {
                traced(&model, &mut both, order, true);
                runs += 1;
            }
        }
    }
    // The questions of the 16,287 runs: 84,266 with the commitment child first, 84,695 with the
    // renunciation child first and 84,460 with a drawn child first.
    assert_eq!((runs, both.questions), (16_287, 84_266 + 84_695 + 84_460));
    // The counterexamples may differ, and some do.
    assert!(0 < both.different && both.different < both.counterexamples);
}

#[test]
fn every_run_on_the_small_instances_ends_with_the_known_answer() {
    let mut same = Same::default();
    let mut one_class = 0;
    for family in FAMILIES {
        let answers = answers(family);
        for model in instances(family) {
            let mut all_nodes = Vec::new();
            for order in ORDERS {
                // A run stops with an error if a check fails, or if the leaves that the oracle
                // returns are not a counterexample in the box asked.
                let before = same.questions;
                let (outcome, steps) = traced(&model, &mut same, order, true);
                one_class += usize::from(model.class_count() == 1) * (same.questions - before);
                assert!(outcome.ended, "{}", model.id);
                assert_eq!(maximal_boxes(&outcome), answers[&model.id], "{} {order:?}", model.id);
                all_nodes.push(nodes(&steps));
            }
            // The oracle answers as a function of the box: the same nodes, in three orders.
            assert!(all_nodes[0] == all_nodes[1] && all_nodes[0] == all_nodes[2], "{}", model.id);
        }
    }
    same.report(one_class, 0);
    assert!(same.questions > 250_000 && one_class > 0);
    // What is kept of the questions before answers many of them.
    assert!(same.kept.limited + 50_000 < same.helped.limited);
}

/// The maximal reasons of a sample by brute force: every box around the sample all of whose
/// cell vectors have its class, and of these the boxes that no other one contains.
fn maximal_reasons(forest: &Forest, sample: &[usize]) -> Vec<Cells> {
    let class = forest.evaluate(sample).1;
    let around: Vec<Cells> = sample
        .iter()
        .zip(&forest.thresholds)
        .map(|(&cell, &last)| {
            (0..=cell).flat_map(|lo| (cell..=last).map(move |hi| (lo, hi))).collect()
        })
        .collect();
    let mut reasons = vec![Vec::new()];
    for intervals in &around {
        reasons = reasons
            .into_iter()
            .flat_map(|b: Cells| intervals.iter().map(move |&i| [b.as_slice(), &[i]].concat()))
            .collect();
    }
    reasons.retain(|b| cell_vectors(b).iter().all(|cells| forest.evaluate(cells).1 == class));
    let inside = |a: &Cells, b: &Cells| a.iter().zip(b).all(|(x, y)| y.0 <= x.0 && x.1 <= y.1);
    let mut maximal: Vec<Cells> = reasons
        .iter()
        .filter(|a| !reasons.iter().any(|b| *a != b && inside(a, b)))
        .cloned()
        .collect();
    maximal.sort();
    maximal
}

#[test]
fn on_random_forests_the_verdicts_and_the_reasons_are_those_of_a_brute_force() {
    let mut same = Same::default();
    let mut draws = Draws(20_261_223);
    let (mut questions, mut counterexamples, mut ties, mut several, mut dead) = (0, 0, 0, 0, 0);
    let (mut many, mut other_leaves, mut wide, mut cut) = (0, 0, 0, 0);
    let (mut large, mut tested, mut tested_maximal) = (0, 0, 0);
    for number in 0..400 {
        let forest = Forest::draw(&mut draws);
        let free = forest.free();
        for _ in 0..3 {
            let sample: Vec<usize> = free.iter().map(|&(_, n)| draws.between(0, n)).collect();
            let model = forest.instance(&format!("random-{number}"), &sample);
            let class = forest.evaluate(&sample).1;
            assert_eq!(model.class, class);
            several += usize::from(forest.classes > 4);
            many += usize::from(forest.classes > 26);
            large += usize::from(forest.trees.len() > 60);
            wide += usize::from(matches!(forest.leaves, Leaves::Wide(_)));
            assert_eq!(model.narrow, !matches!(forest.leaves, Leaves::Wide(_)));
            dead += usize::from(
                model.leaves.len()
                    < forest.trees.iter().flatten().filter(|s| matches!(s, Spot::Leaf(_))).count(),
            );

            // The verdict on boxes: the free box, the box of the sample, boxes around the
            // sample, and boxes that need not hold it.
            let mut boxes = vec![free.clone(), sample.iter().map(|&c| (c, c)).collect()];
            for _ in 0..12 {
                boxes.push(
                    sample
                        .iter()
                        .zip(&free)
                        .map(|(&c, &(_, n))| (draws.between(0, c), draws.between(c, n)))
                        .collect(),
                );
                boxes.push(
                    free.iter()
                        .map(|&(_, n)| {
                            let lo = draws.between(0, n);
                            (lo, draws.between(lo, n))
                        })
                        .collect(),
                );
            }
            for b in &boxes {
                let points: Vec<(Vec<usize>, usize)> =
                    cell_vectors(b).iter().map(|cells| forest.evaluate(cells)).collect();
                // The profile of the box holds the leaves that its cell vectors reach.
                let profile = model.profile(&cell_box(b));
                for (place, leaf) in model.leaves.iter().enumerate() {
                    let reached = points.iter().any(|p| p.0[leaf.tree] == leaf.node);
                    assert_eq!(profile.contains(place), reached, "random-{number} {b:?}");
                }
                let answer = same.ask(&model, &cell_box(b));
                questions += 1;
                assert_eq!(
                    answer.is_none(),
                    points.iter().all(|p| p.1 == class),
                    "random-{number} {b:?}"
                );
                // The oracle by enumeration returns the leaves of the first cell vector of
                // another class: the same verdict, and often other leaves.
                let first = points.iter().find(|p| p.1 != class).map(|p| &p.0);
                let enumerated = Enumerate.ask(&model, &cell_box(b)).map(|leaves| {
                    leaves.iter().map(|&l| model.leaves[l].node).collect::<Vec<usize>>()
                });
                assert_eq!(enumerated.as_ref(), first, "random-{number} {b:?}");
                if let Some(leaves) = answer {
                    // The leaves returned are those of a point of the box of another class.
                    let reached: Vec<usize> =
                        leaves.iter().map(|&l| model.leaves[l].node).collect();
                    assert!(
                        points.iter().any(|p| p.0 == reached && p.1 != class),
                        "random-{number} {b:?}"
                    );
                    other_leaves += usize::from(first != Some(&reached));
                    counterexamples += 1;
                }
            }

            // The runs: in the three orders they end with the maximal reasons of the brute
            // force; stopped by a budget, they have certified only maximal reasons.
            let maximal = maximal_reasons(&forest, &sample);
            for order in ORDERS {
                let (outcome, _) = traced(&model, &mut same, order, true);
                assert!(outcome.ended);
                assert_eq!(maximal_boxes(&outcome), maximal, "random-{number} {order:?}");
                for budget in [3, 10, 30] {
                    // The exact test after the stop: a box that is not certified is said
                    // maximal exactly when it is a maximal reason, and the questions are those
                    // of its extensions by one cell, feature by feature, the lower end first,
                    // up to the first one that is a reason.
                    let stopped = whole(&model, &mut same, order, budget);
                    if stopped.ended {
                        continue;
                    }
                    let mut asked = 0;
                    for reason in &stopped.maximal {
                        let (lo, hi) = (&reason.cells.lo, &reason.cells.hi);
                        let cells: Cells = lo.iter().copied().zip(hi.iter().copied()).collect();
                        let known = maximal.contains(&cells);
                        if reason.certified.is_some() {
                            assert!(known, "random-{number} {order:?} {budget}");
                            assert_eq!(reason.exact, None);
                            continue;
                        }
                        assert_eq!(reason.exact, Some(known), "random-{number} {order:?} {budget}");
                        tested += 1;
                        tested_maximal += usize::from(known);
                        'extensions: for f in 0..cells.len() {
                            let (lo, hi) = cells[f];
                            let lower = (lo > 0).then(|| (lo - 1, hi));
                            let upper = (hi < free[f].1).then(|| (lo, hi + 1));
                            for interval in [lower, upper].into_iter().flatten() {
                                let mut wider = cells.clone();
                                wider[f] = interval;
                                asked += 1;
                                let reason = cell_vectors(&wider)
                                    .iter()
                                    .all(|cells| forest.evaluate(cells).1 == class);
                                if reason {
                                    break 'extensions;
                                }
                            }
                        }
                    }
                    assert_eq!(stopped.exact_questions, Some(asked));
                }
            }

            // A tie at the top of the scores of some cell vector, read off the forest; and a
            // cell vector whose class would be another if the integers were cut to 64 bits.
            let (mut tie, mut other_if_cut) = (false, false);
            for cells in cell_vectors(&free) {
                let (mut score, mut score_cut) =
                    (vec![0i128; forest.classes], vec![0i64; forest.classes]);
                let (reached, class_of_cells) = forest.evaluate(&cells);
                for (tree, &leaf) in forest.trees.iter().zip(&reached) {
                    if let Spot::Leaf(values) = &tree[leaf] {
                        for (c, value) in values.iter().enumerate() {
                            score[c] += value;
                            score_cut[c] = score_cut[c].wrapping_add(*value as i64);
                        }
                    }
                }
                let greatest = *score.iter().max().unwrap();
                tie |= score.iter().filter(|&&s| s == greatest).count() > 1;
                let greatest_cut = *score_cut.iter().max().unwrap();
                other_if_cut |=
                    score_cut.iter().position(|&s| s == greatest_cut) != Some(class_of_cells);
            }
            ties += usize::from(tie);
            cut += usize::from(other_if_cut);
        }
    }
    // What the forests drawn hold: both verdicts, ties, more than four classes, leaves that no
    // point reaches, more than 60 trees; and boxes of both kinds for the exact test.
    println!(
        "{questions} questions, {counterexamples} counterexamples, {other_leaves} of them not \
         that of the enumeration; of 1,200 samples: {ties} with a tie on some cell vector, \
         {several} with more than four classes, {many} with more than 26, {dead} with a leaf that \
         no point reaches, {large} with more than 60 trees, {wide} with integers beyond 64 bits, \
         {cut} whose classes would change if these were cut; exact test: {tested} boxes, \
         {tested_maximal} of them maximal reasons"
    );
    assert_eq!(questions, 400 * 3 * 26);
    assert!(counterexamples > 5_000 && questions - counterexamples > 5_000);
    // Every question of this test, those of the runs and of the exact tests included, had the
    // same leaves for answer in the four ways.
    same.report(0, 0);
    assert!(tested_maximal > 500 && tested - tested_maximal > 500, "{tested} {tested_maximal}");
    assert!(
        ties > 300 && several > 300 && many > 30 && dead > 100 && large > 60 && other_leaves > 0,
        "{ties} {several} {many} {dead} {large} {other_leaves}"
    );
    assert!(wide > 200 && cut > 150 && cut <= wide, "{wide} {cut}");
}
