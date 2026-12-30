//! The trained ensembles of the paper: random forests with the hard and with the soft vote, and
//! boosted trees, of depth 3, 4 and 5, with 20, 50 and 100 trees or rounds, on 33 datasets.
//!
//! The program must read them as the scripts that wrote them do: `ensembles/descriptions.jsonl`
//! holds, for each ensemble, what its script counted and the class that it gave to each sample. The
//! samples of a dataset are the same rows in all its ensembles, and a forest is the same with the
//! two votes. On the smallest ensembles the oracle by branch and bound gives the maximal reasons of
//! the oracle by enumeration; and on all of them what helps its search changes no answer, in the
//! questions of short runs here, and of longer ones on request.

mod common;

use common::{
    descriptions, lines, maximal_boxes, number, text, trained, whole, Both, Same, BUDGET, ORDERS,
};
use maximal_reasons::json::Json;
use maximal_reasons::model::{CellBox, Model, Node};
use maximal_reasons::oracle::{Branch, Enumerate, Oracle};
use maximal_reasons::tableau::{run, Options, Order};

/// The depth of a tree: the tests on its longest path.
fn depth(nodes: &[Node], at: usize) -> usize {
    match nodes[at] {
        Node::Test { left, right, .. } => 1 + depth(nodes, left).max(depth(nodes, right)),
        Node::Leaf { .. } => 0,
    }
}

fn classes(ensemble: &Json, key: &str) -> Vec<usize> {
    let classes = ensemble.field(key).unwrap().array().unwrap();
    classes.iter().map(|class| class.index().unwrap()).collect()
}

/// The first `samples` instances of every ensemble of a kind, against what its script counted. Gives
/// the ensembles, the instances, those whose sums fit in 64 bits, the most classes and the most
/// features.
fn read(kind: &str, samples: usize) -> [usize; 5] {
    let mut counts = [0; 5];
    let mut rows = Vec::new();
    for ensemble in descriptions().iter().filter(|ensemble| text(ensemble, "kind") == kind) {
        let name = text(ensemble, "ensemble");
        let [deep, size] = ["depth", "size"].map(|key| number(ensemble, key));
        let dataset = text(ensemble, "dataset");
        assert_eq!(name, format!("{dataset}.{kind}.{deep}.{size}"));
        let labels = ensemble.field("classes").unwrap().array().unwrap().len();
        // the trees of a round: one for each class, or one in all with two classes; and the numbers
        // at the start, which are one more tree
        let trees = match (kind, labels) {
            ("boosted", 2) => size + 1,
            ("boosted", _) => size * labels + 1,
            _ => size,
        };
        let of_samples = classes(ensemble, "sample_classes");
        let instances = lines(name);
        assert_eq!(instances.len(), 20);
        // The sample at the end of a line, its values and its row: the same in every ensemble of the
        // dataset. The first of them has twenty trees of depth 3.
        let row = |line: &String| line[line.rfind(",\"sample\":").unwrap()..].to_string();
        let of_instances: Vec<String> = instances.iter().map(row).collect();
        if (deep, size) == (3, 20) {
            rows = lines(&format!("{dataset}.hard.3.20")).iter().map(row).collect();
        }
        assert_eq!(rows, of_instances, "{name}");
        for (k, line) in instances.iter().enumerate().take(samples) {
            let model = Model::parse(line).unwrap();
            let of_depth = if deep == 3 { String::new() } else { format!("{deep}-") };
            assert_eq!(model.id, format!("{dataset}-{of_depth}{size}-{:02}", k + 1));
            assert_eq!(model.thresholds.len(), number(ensemble, "features"), "{name}");
            assert_eq!(model.threshold_count(), number(ensemble, "M"), "{name}");
            assert_eq!(model.trees.len(), trees, "{name}");
            // Every leaf of a trained tree is reached by a row of its training part.
            assert_eq!(model.leaves.len(), number(ensemble, "leaves"), "{name}");
            assert_eq!(model.class_count(), labels, "{name}");
            // The class of the sample, as the script computed it, with integers of any size.
            assert_eq!(model.class, of_samples[k], "{name}");
            counts[1] += 1;
            counts[2] += usize::from(model.narrow);
            if k == 0 {
                of_the_leaves(kind, ensemble, &model, trees);
                // No tree is deeper than it was allowed to be, and in a forest some tree is as deep.
                let deepest = model.trees.iter().map(|nodes| depth(nodes, 0)).max().unwrap();
                assert!(deepest == deep || kind == "boosted" && deepest < deep, "{name}");
            }
        }
        counts[0] += 1;
        counts[3] = counts[3].max(labels);
        counts[4] = counts[4].max(number(ensemble, "features"));
    }
    counts
}

/// What the leaves of an ensemble hold.
fn of_the_leaves(kind: &str, ensemble: &Json, model: &Model, trees: usize) {
    for leaf in &model.leaves {
        let not_zero = leaf.values.iter().filter(|&&value| value != 0).count();
        let sum: i128 = leaf.values.iter().sum();
        match kind {
            "hard" => assert!(not_zero == 1 && sum == 1, "{}", model.id),
            // In a leaf the integers add up to the power of two by which the fractions were
            // multiplied, or nearly: the fractions of a leaf are floating-point numbers that add
            // up to 1 but for their rounding.
            "soft" => {
                let scale = 1i128 << number(ensemble, "scale_bits");
                assert!(leaf.values.iter().all(|&value| 0 <= value && value <= scale));
                assert!((sum - scale).abs() <= scale >> 50, "{}: {sum} {scale}", model.id);
            }
            // A leaf counts for the class of its tree only; the last tree is the start.
            _ => assert!(not_zero <= 1 || leaf.tree == trees - 1, "{}", model.id),
        }
    }
}

#[test]
fn the_program_reads_the_forests_with_the_hard_vote_as_the_script_wrote_them() {
    assert_eq!(read("hard", 2), [297, 594, 594, 26, 216]);
}

#[test]
fn the_program_reads_the_forests_with_the_soft_vote_as_the_script_wrote_them() {
    // The integers of their leaves never fit in 64 bits.
    assert_eq!(read("soft", 2), [297, 594, 0, 26, 216]);
}

#[test]
fn the_program_reads_the_boosted_trees_as_the_script_wrote_them() {
    let [ensembles, instances, narrow, classes, features] = read("boosted", 1);
    assert_eq!((ensembles, instances, classes, features), (297, 297, 26, 216));
    assert!(narrow > 0, "{narrow}");
}

/// The questions whose searches go past the limit, and the states that all the searches visit, are
/// a function of the run too. No answer depends on them, so no other test sees a change that only
/// makes the oracle work more. In the last two runs the states are searched by halves after ten
/// states inside them: in runs as short as these the wait of the paper is never over.
#[test]
fn the_oracle_does_the_work_that_it_did() {
    for (name, wait, expected) in [
        ("factors.hard.4.50", Branch::WAIT, [1_865, 1_102, 165_995]),
        ("waveform-40.soft.3.100", Branch::WAIT, [1_547, 464, 111_175]),
        ("letter.boosted.4.50", Branch::WAIT, [1_321, 783, 163_944]),
        ("spectf.soft.4.100", 10, [1_196, 801, 134_481]),
        ("sonar.soft.4.100", 10, [1_495, 1_149, 192_479]),
    ] {
        let model = &trained(name, 1)[0];
        let mut oracle = Branch::new().with_wait(Some(wait));
        let options = Options { order: Order::Commitment, memory: true, budget: 2_000 };
        let outcome = run(model, &mut oracle, &options, None).unwrap();
        let work = [outcome.questions as u64, oracle.limited, oracle.states];
        assert_eq!(work, expected, "{name}");
    }
}

/// Whole runs of the paper have the counts that `record/` has. They are long, so they need all the
/// counterexamples of the memory, also the oldest.
#[test]
fn whole_runs_have_the_counts_of_the_record() {
    for (name, sample, counts, questions) in [
        ("new-thyroid.hard.3.20", 6, [98_652, 30_292, 2_428], [60_738, 87_819, 66_613]),
        ("glass.soft.3.20", 3, [88_678, 25_764, 2_281], [54_459, 78_000, 58_497]),
        ("wdbc.boosted.3.50", 5, [81_814, 17_362, 5_264], [56_452, 65_784, 57_365]),
    ] {
        let model = &trained(name, sample)[sample - 1];
        for (order, questions) in ORDERS.into_iter().zip(questions) {
            let options = Options { order, memory: true, budget: BUDGET };
            let outcome = run(model, &mut Branch::new(), &options, None).unwrap();
            assert!(outcome.ended, "{name} {order:?}");
            let found = [outcome.nodes, outcome.closed_with_reason, outcome.maximal.len()];
            assert_eq!((found, outcome.questions), (counts, questions), "{name} {order:?}");
        }
    }
}

#[test]
fn a_forest_is_the_same_with_the_two_votes() {
    // The same thresholds, the same trees and the same cells of the samples; and the leaf of
    // the hard vote is the first of the greatest fractions of the leaf of the soft vote.
    let all = descriptions();
    let (mut compared, mut other_class) = (0, 0);
    for hard in all.iter().filter(|ensemble| text(ensemble, "kind") == "hard") {
        let name = text(hard, "ensemble").replace(".hard.", ".soft.");
        let soft = all.iter().find(|ensemble| text(ensemble, "ensemble") == name).unwrap();
        let of_the_two = classes(hard, "sample_classes").into_iter();
        other_class +=
            of_the_two.zip(classes(soft, "sample_classes")).filter(|(a, b)| a != b).count();
        compared += 20;
        if number(hard, "size") != 20 {
            continue;
        }
        let (a, b) = (&trained(&name, 1)[0], &trained(text(hard, "ensemble"), 1)[0]);
        assert_eq!((&a.id, &a.thresholds, &a.sample), (&b.id, &b.thresholds, &b.sample));
        assert_eq!(a.trees.len(), b.trees.len());
        for (x, y) in a.trees.iter().flatten().zip(b.trees.iter().flatten()) {
            match (x, y) {
                (
                    Node::Test { feature, q, left, right },
                    Node::Test { feature: f, q: p, left: l, right: r },
                ) => assert_eq!((feature, q, left, right), (f, p, l, r), "{name}"),
                (Node::Leaf { values }, Node::Leaf { values: one_hot }) => {
                    let greatest = values.iter().max().unwrap();
                    let first = values.iter().position(|value| value == greatest);
                    assert_eq!(one_hot.iter().position(|&value| value == 1), first, "{name}");
                }
                _ => panic!("{name}: a leaf in the place of a test"),
            }
        }
    }
    // For some samples the class of the soft vote is not that of the hard vote.
    println!("{other_class} samples of {compared} have another class with the soft vote");
    assert_eq!(compared, 297 * 20);
    assert!(other_class > 0);
}

/// The runs of some ensembles with the two oracles, on the first `samples` samples, in the three
/// orders: they end, and the maximal reasons depend neither on the oracle nor on the order. The
/// oracle by branch and bound is helped after `limit` states of a search.
fn the_two_oracles_give_the_same_maximal_reasons(kind: &str, samples: usize, limit: u64) {
    let (mut runs, mut reasons, mut other_nodes, mut limited) = (0, 0, 0, 0);
    for dataset in ["haberman", "iris", "lupus"] {
        for model in trained(&format!("{dataset}.{kind}.3.20"), samples) {
            let mut all = Vec::new();
            for order in ORDERS {
                let first = whole(&model, &mut Enumerate, order, BUDGET);
                let mut branch = Branch::with_limit(Some(limit));
                let second = whole(&model, &mut branch, order, BUDGET);
                assert!(first.ended && second.ended, "{}", model.id);
                limited += branch.limited;
                other_nodes += usize::from(first.nodes != second.nodes);
                all.extend([maximal_boxes(&first), maximal_boxes(&second)]);
                runs += 2;
            }
            assert!(all.iter().all(|boxes| boxes == &all[0]), "{}", model.id);
            reasons += all[0].len();
        }
    }
    println!(
        "{kind}: {runs} runs, {reasons} maximal reasons, {other_nodes} pairs with different \
         nodes, {limited} questions past a limit of {limit} states"
    );
    assert!(runs == 18 * samples && reasons >= 3 * samples && other_nodes > 0 && limited > 100);
}

#[test]
fn on_small_forests_with_the_hard_vote_the_two_oracles_give_the_same_maximal_reasons() {
    the_two_oracles_give_the_same_maximal_reasons("hard", 20, 20);
}

#[test]
fn on_small_forests_with_the_soft_vote_the_two_oracles_give_the_same_maximal_reasons() {
    the_two_oracles_give_the_same_maximal_reasons("soft", 20, 50);
}

#[test]
fn on_small_boosted_trees_the_two_oracles_give_the_same_maximal_reasons() {
    the_two_oracles_give_the_same_maximal_reasons("boosted", 20, 10);
}

/// The first `samples` samples of every ensemble of a kind with at most `size` trees or rounds, with
/// the commitment child and with the renunciation child first, stopped after `budget` nodes and
/// followed by the exact test: every question is asked in the four ways of `common::Same`, and the
/// leaves returned must be the same. With the renunciation child first only the datasets with at
/// most 40 features are taken: the exact test asks about every extension of a box by one cell, two
/// for each feature, and few boxes are certified.
fn the_help_changes_no_answer(kind: &str, size: usize, samples: usize, budget: usize) -> Same {
    let mut same = Same::default();
    for ensemble in descriptions() {
        if text(&ensemble, "kind") != kind || number(&ensemble, "size") > size {
            continue;
        }
        for model in trained(text(&ensemble, "ensemble"), samples) {
            whole(&model, &mut same, Order::Commitment, budget);
            if number(&ensemble, "features") <= 40 {
                whole(&model, &mut same, Order::Renunciation, budget / 4);
            }
        }
    }
    same
}

#[test]
fn on_the_forests_with_the_hard_vote_the_help_changes_no_answer() {
    let same = the_help_changes_no_answer("hard", 20, 1, 60);
    same.report(0, 100);
    assert!(same.questions > 5_000 && same.counterexamples > 2_000);
}

#[test]
fn on_the_forests_with_the_soft_vote_the_help_changes_no_answer() {
    let same = the_help_changes_no_answer("soft", 20, 1, 60);
    same.report(0, 100);
    assert!(same.questions > 5_000 && same.counterexamples > 2_000);
}

#[test]
fn on_the_boosted_trees_the_help_changes_no_answer() {
    let same = the_help_changes_no_answer("boosted", 20, 1, 60);
    same.report(0, 100);
    assert!(same.questions > 5_000 && same.counterexamples > 2_000);
}

/// The oracle helped from the first state, and for each question whose answer is a reason the
/// states that its searches have visited.
struct Reasons(Branch, Vec<u64>);

impl Oracle for Reasons {
    fn ask(&mut self, model: &Model, b: &CellBox) -> Option<Vec<usize>> {
        let before = self.0.states;
        let answer = self.0.ask(model, b);
        if answer.is_none() {
            self.1.push(self.0.states - before);
        }
        answer
    }
}

#[test]
fn most_reasons_are_seen_at_the_first_state_of_each_class() {
    // This is what the passes on a box are for: with one pass, half of these reasons would need
    // more states. The beginning of a run with two classes to exclude.
    let model = &trained("waveform-40.boosted.3.100", 1)[0];
    let mut oracle = Reasons(Branch::with_limit(Some(0)).without_facts(), Vec::new());
    let options = Options { order: Order::Renunciation, memory: true, budget: 500 };
    run(model, &mut oracle, &options, None).unwrap();
    let first = oracle.1.iter().filter(|&&states| states == 2).count();
    let most = oracle.1.iter().max().unwrap();
    println!("{} reasons, {first} at the first states; at most {most} states", oracle.1.len());
    assert_eq!((oracle.1.len(), first, *most), (354, 340, 24));
}

// The tests below take minutes or hours. They are run on request, with
// `cargo test --test trained -- --ignored`.

#[test]
#[ignore]
fn the_program_reads_all_the_instances_as_the_scripts_wrote_them() {
    assert_eq!(read("hard", 20)[..2], [297, 5_940]);
    assert_eq!(read("soft", 20)[..2], [297, 5_940]);
    assert_eq!(read("boosted", 20)[..2], [297, 5_940]);
}

#[test]
#[ignore]
fn in_longer_runs_on_the_hard_vote_the_help_changes_no_answer() {
    let same = the_help_changes_no_answer("hard", 100, 1, 1_000);
    same.report(0, 100_000);
}

#[test]
#[ignore]
fn in_longer_runs_on_the_soft_vote_the_help_changes_no_answer() {
    let same = the_help_changes_no_answer("soft", 100, 1, 1_000);
    same.report(0, 100_000);
}

#[test]
#[ignore]
fn in_longer_runs_on_the_boosted_trees_the_help_changes_no_answer() {
    let same = the_help_changes_no_answer("boosted", 100, 1, 1_000);
    same.report(0, 100_000);
}

/// Every question of the runs of an ensemble, in the three orders, put to the two oracles: the
/// same verdict, and the run goes on with the answer of the oracle by branch and bound. The
/// ensemble must have fewer than 300,000 cell vectors.
fn the_two_oracles_agree_on_every_question(ensemble: &str) {
    let mut both = Both { answers_as_branch: true, ..Both::default() };
    let mut reasons = 0;
    for model in trained(ensemble, 20) {
        let vectors: u128 = model.thresholds.iter().map(|&last| last as u128 + 1).product();
        assert!(vectors < 300_000, "{ensemble}");
        let mut all = Vec::new();
        for order in ORDERS {
            let outcome = whole(&model, &mut both, order, BUDGET);
            assert!(outcome.ended, "{}", model.id);
            all.push(maximal_boxes(&outcome));
        }
        assert!(all[0] == all[1] && all[0] == all[2], "{}", model.id);
        reasons += all[0].len();
    }
    println!(
        "{ensemble}: {} questions put to the two oracles, {} counterexamples, {} of them not the \
         same leaves; {reasons} maximal reasons",
        both.questions, both.counterexamples, both.different
    );
}

#[test]
#[ignore]
fn the_two_oracles_agree_on_haberman() {
    ["20", "50", "100"].iter().for_each(|size| {
        the_two_oracles_agree_on_every_question(&format!("haberman.hard.3.{size}"));
    });
}

#[test]
#[ignore]
fn the_two_oracles_agree_on_iris() {
    ["20", "50", "100"].iter().for_each(|size| {
        the_two_oracles_agree_on_every_question(&format!("iris.hard.3.{size}"));
    });
}

#[test]
#[ignore]
fn the_two_oracles_agree_on_lupus() {
    ["20", "50", "100"].iter().for_each(|size| {
        the_two_oracles_agree_on_every_question(&format!("lupus.hard.3.{size}"));
    });
}

#[test]
#[ignore]
fn the_two_oracles_agree_on_banknote() {
    the_two_oracles_agree_on_every_question("banknote.hard.3.20");
}
