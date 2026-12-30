//! The run of the paper on its running example (the example "A run of the tableau"), node by
//! node, and what the paper says of the two orders on it.

use maximal_reasons::model::{CellBox, Model};
use maximal_reasons::oracle::{Enumerate, Oracle};
use maximal_reasons::tableau::{run, Kind, Options, Order, Outcome, Rule, Step};

/// The running example with the sample z0 = (1.5, 1.5), or with x0 = (3.1, 0.2).
fn running_example(name: &str) -> Model {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/small/instances/fixed.jsonl");
    let text = std::fs::read_to_string(path).unwrap();
    let line = text.lines().find(|line| line.contains(&format!("\"id\":\"{name}\""))).unwrap();
    Model::parse(line).unwrap()
}

fn boxed(x1: [usize; 2], x2: [usize; 2]) -> CellBox {
    CellBox { lo: vec![x1[0], x2[0]], hi: vec![x1[1], x2[1]] }
}

/// The oracle of the example: for each box that the run asks about, the cell vector whose
/// leaves it returns, or nothing if the box is a reason.
struct Scripted(Vec<(CellBox, Option<[usize; 2]>)>);

impl Oracle for Scripted {
    fn ask(&mut self, model: &Model, b: &CellBox) -> Option<Vec<usize>> {
        let (_, answer) =
            self.0.iter().find(|(asked, _)| asked == b).expect("a question of the example");
        answer.map(|cells| model.reach(&cells))
    }
}

// The boxes of the example. The cells of x1 are 0, 1, 2 around its thresholds 2.5 and 4, and
// those of x2 around 1 and 2.
fn i0() -> CellBox {
    boxed([0, 0], [1, 1])
}
fn free() -> CellBox {
    boxed([0, 2], [0, 2])
}
/// R1: x1 <= 2.5.
fn r1() -> CellBox {
    boxed([0, 0], [0, 2])
}
/// R2: x1 <= 4 and 1 < x2 <= 2.
fn r2() -> CellBox {
    boxed([0, 1], [1, 1])
}
/// x2 <= 2.
fn low() -> CellBox {
    boxed([0, 2], [0, 1])
}
/// 1 < x2 <= 2.
fn band() -> CellBox {
    boxed([0, 2], [1, 1])
}

fn example(order: Order) -> (Outcome, Vec<Step>) {
    let model = running_example("running-example-z0");
    let mut oracle = Scripted(vec![
        (free(), Some([1, 2])), // kappa = {a3, b3, c2}
        (r1(), None),
        (r2(), None),
        (low(), Some([1, 0])),  // kappa' = {a2, b1, c1}
        (band(), Some([2, 1])), // kappa'' = {a3, b2, c3}
    ]);
    let mut steps = Vec::new();
    let options = Options { order, memory: true, budget: 100 };
    let outcome = run(&model, &mut oracle, &options, Some(&mut steps)).unwrap();
    (outcome, steps)
}

/// A step as the example gives it: the corridor, whether the oracle is asked, the rule and,
/// for a split, the leaves of the counterexample (by their nodes in the three trees), the
/// feature and the number of the threshold, and whether the commitment child is created.
type Expected = (Kind, CellBox, CellBox, bool, Rule, Option<([usize; 3], usize, usize, bool)>);

fn assert_steps(steps: &[Step], expected: &[Expected]) {
    assert_eq!(steps.len(), expected.len());
    for (number, (step, want)) in steps.iter().zip(expected).enumerate() {
        let split = step.split.as_ref().map(|s| {
            let leaves: [usize; 3] = s.counterexample.clone().try_into().unwrap();
            (leaves, s.feature, s.q, s.commitment_child)
        });
        let got: Expected =
            (step.kind, step.inner.clone(), step.outer.clone(), step.asked, step.rule, split);
        assert_eq!(&got, want, "step {}", number + 1);
    }
}

// The leaves, by their nodes in the trees: a1, a2, a3 are the nodes 1, 3, 4 of the first tree;
// b1, b2, b3 the nodes 2, 3, 4 of the second; c1, c2, c3 the nodes 2, 3, 4 of the third.
const KAPPA: [usize; 3] = [4, 4, 3];
const KAPPA1: [usize; 3] = [3, 2, 2];
const KAPPA2: [usize; 3] = [4, 3, 4];

#[test]
fn the_six_steps_of_the_example() {
    // The run of the example decides the renunciation child first.
    let (outcome, steps) = example(Order::Renunciation);
    assert_steps(
        &steps,
        &[
            // 1. The root: kappa; u is the root of T1, x1 <= 2.5; both children.
            (Kind::Root, i0(), free(), true, Rule::Split, Some((KAPPA, 0, 1, true))),
            // 2. (I0, R1): R1 is a reason.
            (Kind::Renunciation, i0(), r1(), true, Rule::Reason, None),
            // 3. (R2, free), a commitment child: R2 is a reason; the same kappa, of which only
            //    b3 is outside the profile of R2; u is the root of T2, x2 <= 2; no commitment child.
            (Kind::Commitment, r2(), free(), true, Rule::Split, Some((KAPPA, 1, 2, false))),
            // 4. (R2, x2 <= 2): kappa'; the split takes a2 and the threshold 1 of x2.
            (Kind::Renunciation, r2(), low(), true, Rule::Split, Some((KAPPA1, 1, 1, false))),
            // 5. (R2, 1 < x2 <= 2): kappa''; the split takes b2 and the threshold 4 of x1.
            (Kind::Renunciation, r2(), band(), true, Rule::Split, Some((KAPPA2, 0, 2, false))),
            // 6. (R2, R2): the two boxes are equal, and nothing is asked.
            (Kind::Renunciation, r2(), r2(), false, Rule::Reason, None),
        ],
    );
    // Six nodes, five calls to the oracle, three commitment children not created.
    assert!(outcome.ended);
    assert_eq!((outcome.nodes, outcome.questions, outcome.closed_with_reason), (6, 5, 2));
    assert_eq!(
        steps.iter().filter(|s| s.split.as_ref().is_some_and(|s| !s.commitment_child)).count(),
        3
    );
    // R1 is found at node 2 and certified at node 3; R2 is found at node 3 and certified at
    // node 6, the last.
    let found: Vec<_> =
        outcome.maximal.iter().map(|m| (m.cells.clone(), m.found, m.closed, m.certified)).collect();
    assert_eq!(found, [(r1(), 2, Some(2), Some(3)), (r2(), 3, Some(6), Some(6))]);
}

#[test]
fn the_example_with_the_commitment_child_first() {
    let (outcome, steps) = example(Order::Commitment);
    assert_steps(
        &steps,
        &[
            (Kind::Root, i0(), free(), true, Rule::Split, Some((KAPPA, 0, 1, true))),
            (Kind::Commitment, r2(), free(), true, Rule::Split, Some((KAPPA, 1, 2, false))),
            (Kind::Renunciation, r2(), low(), true, Rule::Split, Some((KAPPA1, 1, 1, false))),
            (Kind::Renunciation, r2(), band(), true, Rule::Split, Some((KAPPA2, 0, 2, false))),
            (Kind::Renunciation, r2(), r2(), false, Rule::Reason, None),
            (Kind::Renunciation, i0(), r1(), true, Rule::Reason, None),
        ],
    );
    // R2 is found at node 2 and certified first, at node 5, within the bound 2M = 8.
    assert_eq!((outcome.nodes, outcome.questions), (6, 5));
    let found: Vec<_> =
        outcome.maximal.iter().map(|m| (m.cells.clone(), m.found, m.closed, m.certified)).collect();
    assert_eq!(found, [(r2(), 2, Some(5), Some(5)), (r1(), 6, Some(6), Some(6))]);
}

#[test]
fn the_example_without_the_memory() {
    // The memory answers no question of this run: the same six steps.
    let model = running_example("running-example-z0");
    let mut oracle = Scripted(vec![
        (free(), Some([1, 2])),
        (r1(), None),
        (r2(), None),
        (low(), Some([1, 0])),
        (band(), Some([2, 1])),
    ]);
    let options = Options { order: Order::Renunciation, memory: false, budget: 100 };
    let outcome = run(&model, &mut oracle, &options, None).unwrap();
    assert_eq!((outcome.nodes, outcome.questions), (6, 5));
}

#[test]
fn the_two_samples_with_the_oracle_by_enumeration() {
    // z0 has the two maximal reasons R1 and R2; x0 has one, x1 > 2.5 and x2 <= 1.
    for order in [Order::Commitment, Order::Renunciation, Order::Drawn] {
        let options = Options { order, memory: true, budget: 100 };
        let z0 =
            run(&running_example("running-example-z0"), &mut Enumerate, &options, None).unwrap();
        let mut boxes: Vec<CellBox> = z0.maximal.iter().map(|m| m.cells.clone()).collect();
        boxes.sort_by_key(|b| b.hi.clone());
        assert_eq!(boxes, [r1(), r2()]);
        let x0 =
            run(&running_example("running-example-x0"), &mut Enumerate, &options, None).unwrap();
        let boxes: Vec<CellBox> = x0.maximal.iter().map(|m| m.cells.clone()).collect();
        assert_eq!(boxes, [boxed([1, 2], [0, 0])]);
    }
}

#[test]
fn a_run_stopped_by_the_budget() {
    // After three nodes of the example R1 is found and certified, R2 is found, and one leaf is open.
    let model = running_example("running-example-z0");
    let mut oracle = Scripted(vec![(free(), Some([1, 2])), (r1(), None), (r2(), None)]);
    let options = Options { order: Order::Renunciation, memory: true, budget: 3 };
    let outcome = run(&model, &mut oracle, &options, None).unwrap();
    assert!(!outcome.ended);
    assert_eq!((outcome.nodes, outcome.questions), (3, 3));
    assert_eq!(outcome.progress, [(1, 0, 0), (2, 1, 0)]);
    let found: Vec<_> = outcome.maximal.iter().map(|m| (m.cells.clone(), m.certified)).collect();
    assert_eq!(found, [(r1(), Some(3)), (r2(), None)]);
}
