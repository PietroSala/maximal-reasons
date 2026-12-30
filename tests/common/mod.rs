//! What the tests share: the small instances and their known answers, the trained ensembles, a run
//! with its nodes, the oracle asked in several ways, and forests drawn at random.
#![allow(dead_code)]

use std::collections::HashMap;
use std::process::Command;

use maximal_reasons::json::Json;
use maximal_reasons::model::{CellBox, Model};
use maximal_reasons::oracle::{Branch, Enumerate, Oracle};
use maximal_reasons::tableau::{exact_test, run, Options, Order, Outcome, Step};

pub const FAMILIES: [&str; 5] = ["fixed", "g1", "g2-proper", "g3-tiny", "stumps"];
pub const ORDERS: [Order; 3] = [Order::Commitment, Order::Renunciation, Order::Drawn];
/// More nodes than any run on a small instance has.
pub const BUDGET: usize = 100_000;

fn path(name: &str) -> String {
    format!("{}/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn read(name: &str) -> String {
    std::fs::read_to_string(path(name)).unwrap()
}

/// The small instances of a family.
pub fn instances(family: &str) -> Vec<Model> {
    let text = read(&format!("small/instances/{family}.jsonl"));
    text.lines().map(|line| Model::parse(line).unwrap()).collect()
}

/// A box as a list of intervals of cells.
pub type Cells = Vec<(usize, usize)>;

/// The known answers of a family: for each instance, its maximal reasons, sorted.
pub fn answers(family: &str) -> HashMap<String, Vec<Cells>> {
    let mut answers = HashMap::new();
    let interval = |i: &Json| {
        let ends = i.array().unwrap();
        (ends[0].index().unwrap(), ends[1].index().unwrap())
    };
    for line in read(&format!("small/answers/{family}.jsonl")).lines() {
        let json = Json::parse(line).unwrap();
        let boxes = json.field("maximal").unwrap().array().unwrap();
        let mut maximal: Vec<Cells> =
            boxes.iter().map(|b| b.array().unwrap().iter().map(interval).collect()).collect();
        maximal.sort();
        answers.insert(json.field("id").unwrap().string().unwrap().to_string(), maximal);
    }
    answers
}

/// What was counted of each trained ensemble when it was trained.
pub fn descriptions() -> Vec<Json> {
    read("ensembles/descriptions.jsonl").lines().map(|line| Json::parse(line).unwrap()).collect()
}

pub fn text<'a>(json: &'a Json, key: &str) -> &'a str {
    json.field(key).unwrap().string().unwrap()
}

pub fn number(json: &Json, key: &str) -> usize {
    json.field(key).unwrap().index().unwrap()
}

/// The instances of a trained ensemble, as `scripts/ensembles.py` writes them: one line for each of
/// its twenty samples.
pub fn lines(ensemble: &str) -> Vec<String> {
    let output = Command::new("python3")
        .args([path("scripts/ensembles.py").as_str(), ensemble])
        .output()
        .expect("python3, which writes the instances of the ensembles");
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    String::from_utf8(output.stdout).unwrap().lines().map(str::to_string).collect()
}

/// The first instances of a trained ensemble.
pub fn trained(ensemble: &str, samples: usize) -> Vec<Model> {
    lines(ensemble).iter().take(samples).map(|line| Model::parse(line).unwrap()).collect()
}

/// The maximal boxes of the history of a run, sorted.
pub fn maximal_boxes(outcome: &Outcome) -> Vec<Cells> {
    let mut boxes: Vec<Cells> = outcome
        .maximal
        .iter()
        .map(|m| m.cells.lo.iter().copied().zip(m.cells.hi.iter().copied()).collect())
        .collect();
    boxes.sort();
    boxes
}

/// A run with its steps.
pub fn traced(
    model: &Model,
    oracle: &mut dyn Oracle,
    order: Order,
    memory: bool,
) -> (Outcome, Vec<Step>) {
    let mut steps = Vec::new();
    let options = Options { order, memory, budget: BUDGET };
    let outcome = run(model, oracle, &options, Some(&mut steps))
        .unwrap_or_else(|error| panic!("instance {}, {order:?}: {error}", model.id));
    (outcome, steps)
}

/// A run as the program makes it: with the exact test, if it stops.
pub fn whole(model: &Model, oracle: &mut dyn Oracle, order: Order, budget: usize) -> Outcome {
    let options = Options { order, memory: true, budget };
    let mut outcome = run(model, oracle, &options, None)
        .unwrap_or_else(|error| panic!("instance {}, {order:?}: {error}", model.id));
    if !outcome.ended {
        exact_test(model, oracle, &mut outcome).unwrap();
    }
    outcome
}

/// The nodes of a run, whatever the order in which they were decided.
pub fn nodes(steps: &[Step]) -> Vec<String> {
    let mut nodes: Vec<String> = steps
        .iter()
        .map(|s| {
            let split = s.split.as_ref().map(|x| (x.feature, x.q));
            format!("{:?} {:?} {:?} {:?} {split:?}", s.kind, s.inner, s.outer, s.rule)
        })
        .collect();
    nodes.sort();
    nodes
}

/// Asks the two oracles and requires the same verdict, and of the oracle by branch and bound a
/// counterexample that is one. It answers as one of the two does, so that a run asks the boxes
/// of the runs made with that oracle.
#[derive(Default)]
pub struct Both {
    /// The oracle by branch and bound, as it is in the runs of the paper.
    pub branch: Branch,
    /// Whether the answer is that of the oracle by branch and bound.
    pub answers_as_branch: bool,
    pub questions: usize,
    pub counterexamples: usize,
    /// The counterexamples of the two oracles that are not the same leaves.
    pub different: usize,
}

impl Oracle for Both {
    fn ask(&mut self, model: &Model, b: &CellBox) -> Option<Vec<usize>> {
        let (first, second) = (Enumerate.ask(model, b), self.branch.ask(model, b));
        self.questions += 1;
        assert_eq!(first.is_some(), second.is_some(), "{}: the verdict on {b:?}", model.id);
        if let Some(leaves) = &second {
            assert!(model.is_counterexample_in(leaves, b), "{}: {leaves:?} in {b:?}", model.id);
            self.counterexamples += 1;
            self.different += usize::from(first.as_ref() != Some(leaves));
        }
        if self.answers_as_branch {
            second
        } else {
            first
        }
    }
}

/// Asks the oracle by branch and bound five times: with its search alone; with the help from the
/// first state and nothing kept of the questions before; with the same help and what is kept; with
/// the help after a few states, and with a search by halves after a few states, their number
/// changing from a question to the next. The five answers must be the same leaves, not only the same
/// verdict: what helps the search changes no answer.
pub struct Same {
    /// The search alone, but for the few that visit more than `ALONE` states, which on some trained
    /// ensembles would take hours: after so many they are helped too.
    pub alone: Branch,
    pub helped: Branch,
    pub kept: Branch,
    /// With the limits 1, 2, 3, 5, 8, 20 and 50, one for each question in turn, and what each keeps
    /// of its questions.
    pub after: Vec<Branch>,
    /// With the help from the first state, and a state searched by halves after 0, 1, 2, 5, 10 and 30
    /// states inside it, one for each question in turn. It keeps nothing: so the questions that the
    /// others know are searched here.
    pub halved: Vec<Branch>,
    pub questions: usize,
    pub counterexamples: usize,
}

const ALONE: u64 = 200_000;

impl Default for Same {
    fn default() -> Same {
        Same {
            alone: Branch::with_limit(Some(ALONE)).without_facts(),
            helped: Branch::with_limit(Some(0)).without_facts(),
            kept: Branch::with_limit(Some(0)),
            after: [1, 2, 3, 5, 8, 20, 50].map(|limit| Branch::with_limit(Some(limit))).into(),
            halved: [0, 1, 2, 5, 10, 30]
                .map(|wait| Branch::with_limit(Some(0)).with_wait(Some(wait)).without_facts())
                .into(),
            questions: 0,
            counterexamples: 0,
        }
    }
}

impl Oracle for Same {
    fn ask(&mut self, model: &Model, b: &CellBox) -> Option<Vec<usize>> {
        let answer = self.alone.ask(model, b);
        assert_eq!(self.helped.ask(model, b), answer, "{}: with the help, {b:?}", model.id);
        assert_eq!(self.kept.ask(model, b), answer, "{}: with what is kept, {b:?}", model.id);
        let turn = self.questions % self.after.len();
        assert_eq!(self.after[turn].ask(model, b), answer, "{}: turn {turn}, {b:?}", model.id);
        let turn = self.questions % self.halved.len();
        assert_eq!(self.halved[turn].ask(model, b), answer, "{}: halves {turn}, {b:?}", model.id);
        self.questions += 1;
        self.counterexamples += usize::from(answer.is_some());
        answer
    }
}

impl Same {
    /// What was asked, in a line; and that all of it was: every question has gone past the limit
    /// at 0, but where there is one class; and with a few states some have, and some have not. At
    /// most `long` questions have a search that is too long to be made alone.
    pub fn report(&self, one_class: usize, long: u64) {
        let after: u64 = self.after.iter().map(|branch| branch.limited).sum();
        println!(
            "{} questions, {} counterexamples; past the limit after a few states {after}, with \
             what is kept {}, alone {}; states of the search alone {}, with the help from the \
             first state {}, with what is kept {}",
            self.questions,
            self.counterexamples,
            self.kept.limited,
            self.alone.limited,
            self.alone.states,
            self.helped.states,
            self.kept.states
        );
        assert!(self.alone.limited <= long, "{}", self.alone.limited);
        assert_eq!(self.helped.limited as usize + one_class, self.questions);
        assert!(0 < after && (after as usize) < self.questions, "{after}");
        assert!(0 < self.kept.limited && self.kept.limited <= self.helped.limited);
        assert!(self.kept.states <= self.helped.states);
    }
}

/// The generator SplitMix64, for the forests and the boxes drawn in the tests.
pub struct Draws(pub u64);

impl Draws {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A number from `low` to `high`, both included.
    pub fn between(&mut self, low: usize, high: usize) -> usize {
        low + (self.next() % (high - low + 1) as u64) as usize
    }
}

/// A node of a tree drawn here: a test on the threshold number `q` of a feature, or a leaf.
pub enum Spot {
    Test { f: usize, q: usize, left: usize, right: usize },
    Leaf(Vec<i128>),
}

/// What the leaves of a forest drawn here hold.
#[derive(Clone, Copy, PartialEq)]
pub enum Leaves {
    /// One class each.
    OneHot,
    /// An integer from 0 to 2 for each class.
    Small,
    /// A multiple of 2^72 for each class, as large as the fractions of the soft vote once they
    /// are made integers; and, if `true`, a small integer added to it. The large parts of two
    /// classes are often equal, and then the small ones decide.
    Wide(bool),
}

/// A forest drawn at random, kept apart from the program: a brute force reads it.
pub struct Forest {
    /// The number of the thresholds of each feature.
    pub thresholds: Vec<usize>,
    pub trees: Vec<Vec<Spot>>,
    pub classes: usize,
    pub leaves: Leaves,
}

impl Forest {
    /// Two to four features with at most four thresholds each, one to twelve trees of depth at
    /// most three, two to seven classes, and for one forest in four eight to thirty classes,
    /// more than any dataset of the paper has. One forest in eight has thirty to a hundred and
    /// twenty trees, as many as the trained forests and more: the cell vectors are as few. The
    /// leaves are one-hot, or hold small integers, so that ties are frequent, or large ones. A
    /// test may repeat a test above it: then a leaf is reached by no point.
    pub fn draw(draws: &mut Draws) -> Forest {
        let features = draws.between(2, 4);
        let mut thresholds: Vec<usize> = (0..features).map(|_| draws.between(1, 4)).collect();
        let classes =
            if draws.between(0, 3) == 0 { draws.between(8, 30) } else { draws.between(2, 7) };
        let leaves = match draws.between(0, 3) {
            0 | 1 => Leaves::OneHot,
            2 => Leaves::Small,
            _ => Leaves::Wide(draws.between(0, 1) == 0),
        };
        let many = draws.between(0, 7) == 0;
        let mut trees = Vec::new();
        for _ in 0..if many { draws.between(30, 120) } else { draws.between(1, 12) } {
            let mut tree = Vec::new();
            Forest::grow(draws, &thresholds, classes, leaves, 0, &mut tree);
            trees.push(tree);
        }
        // A threshold that no test uses is dropped, and the others are numbered again.
        for (f, count) in thresholds.iter_mut().enumerate() {
            let mut used = vec![false; *count + 1];
            for spot in trees.iter().flatten() {
                if let Spot::Test { f: g, q, .. } = spot {
                    if *g == f {
                        used[*q] = true;
                    }
                }
            }
            let number: Vec<usize> =
                (0..=*count).map(|q| used[..=q].iter().filter(|&&u| u).count()).collect();
            for spot in trees.iter_mut().flatten() {
                if let Spot::Test { f: g, q, .. } = spot {
                    if *g == f {
                        *q = number[*q];
                    }
                }
            }
            *count = number[*count];
        }
        Forest { thresholds, trees, classes, leaves }
    }

    /// Adds a subtree to `tree`, its root first, and returns the place of the root.
    fn grow(
        draws: &mut Draws,
        thresholds: &[usize],
        classes: usize,
        leaves: Leaves,
        depth: usize,
        tree: &mut Vec<Spot>,
    ) -> usize {
        let place = tree.len();
        if depth == 3 || draws.between(0, 3) == 0 {
            let values = match leaves {
                Leaves::OneHot => {
                    let class = draws.between(0, classes - 1);
                    (0..classes).map(|c| i128::from(c == class)).collect()
                }
                Leaves::Small => (0..classes).map(|_| draws.between(0, 2) as i128).collect(),
                Leaves::Wide(low) => (0..classes)
                    .map(|_| {
                        let high = (draws.between(0, 2) as i128) << 72;
                        high + if low { draws.between(0, 2) as i128 } else { 0 }
                    })
                    .collect(),
            };
            tree.push(Spot::Leaf(values));
        } else {
            let f = draws.between(0, thresholds.len() - 1);
            let q = draws.between(1, thresholds[f]);
            tree.push(Spot::Test { f, q, left: 0, right: 0 });
            let l = Forest::grow(draws, thresholds, classes, leaves, depth + 1, tree);
            let r = Forest::grow(draws, thresholds, classes, leaves, depth + 1, tree);
            if let Spot::Test { left, right, .. } = &mut tree[place] {
                (*left, *right) = (l, r);
            }
        }
        place
    }

    /// The free box: every cell of every feature.
    pub fn free(&self) -> Cells {
        self.thresholds.iter().map(|&last| (0, last)).collect()
    }

    /// The instance, as the program reads it, with the sample in the cells given.
    pub fn instance(&self, name: &str, sample: &[usize]) -> Model {
        let list = |items: Vec<String>| format!("[{}]", items.join(","));
        let thresholds =
            self.thresholds.iter().map(|&n| list((1..=n).map(|q| format!("\"{q}\"")).collect()));
        let spot = |spot: &Spot| match spot {
            Spot::Test { f, q, left, right } => {
                format!("{{\"f\":{f},\"q\":{q},\"l\":{left},\"r\":{right}}}")
            }
            Spot::Leaf(values) => format!("{{\"v\":{values:?}}}"),
        };
        let trees = self.trees.iter().map(|tree| list(tree.iter().map(spot).collect()));
        let text = format!(
            "{{\"id\":\"{name}\",\"thresholds\":{},\"trees\":{},\"cells\":{sample:?}}}",
            list(thresholds.collect()),
            list(trees.collect())
        );
        Model::parse(&text).unwrap()
    }

    /// The leaf that a cell vector reaches in each tree, by its node, and its class: the least
    /// class with the greatest sum.
    pub fn evaluate(&self, cells: &[usize]) -> (Vec<usize>, usize) {
        let mut score = vec![0i128; self.classes];
        let mut reached = Vec::new();
        for tree in &self.trees {
            let mut at = 0;
            loop {
                match &tree[at] {
                    // on the left the values up to the threshold: the cells below q
                    Spot::Test { f, q, left, right } => {
                        at = if cells[*f] < *q { *left } else { *right }
                    }
                    Spot::Leaf(values) => {
                        for (c, value) in values.iter().enumerate() {
                            score[c] += value;
                        }
                        break;
                    }
                }
            }
            reached.push(at);
        }
        let greatest = *score.iter().max().unwrap();
        (reached, score.iter().position(|&s| s == greatest).unwrap())
    }
}

/// Every cell vector of a box, the last feature fastest.
pub fn cell_vectors(b: &Cells) -> Vec<Vec<usize>> {
    let mut vectors = vec![Vec::new()];
    for &(lo, hi) in b {
        vectors = vectors
            .into_iter()
            .flat_map(|v| (lo..=hi).map(move |cell| [v.as_slice(), &[cell]].concat()))
            .collect();
    }
    vectors
}

pub fn cell_box(b: &Cells) -> CellBox {
    CellBox { lo: b.iter().map(|i| i.0).collect(), hi: b.iter().map(|i| i.1).collect() }
}
