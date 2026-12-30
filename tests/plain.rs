//! The program against a plain one, written here from the definitions with none of its shortcuts.
//!
//! In the plain one every state of a search looks again for the leaves that its box reaches, in
//! every tree, and nothing helps the search; the memory is the list of all the counterexamples and
//! of all the boxes found, read from its beginning at every node; after every node the certificate
//! is tested on every box of the history, against every open leaf; and the exact test asks about
//! whole boxes. It takes the trees of an instance as the program has read them, and shares no other
//! code with it. The line that it writes for a run must be that of the program, byte for byte, and
//! so must its steps be: on the small instances, on forests drawn at random, with integers beyond
//! 64 bits among them, and on the beginning of runs on the trained ensembles.

mod common;

use std::cmp::Reverse;

use common::{
    cell_box, descriptions, instances, number, text, trained, Cells, Draws, Forest, Leaves,
    FAMILIES, ORDERS,
};
use maximal_reasons::model::{Model, Node};
use maximal_reasons::oracle::{Branch, Enumerate, Oracle};
use maximal_reasons::output::run_line;
use maximal_reasons::tableau::{exact_test, run, Kind, Options, Order, Rule, SplitStep, Step};

fn meets(a: &Cells, b: &Cells) -> bool {
    a.iter().zip(b).all(|(x, y)| x.0 <= y.1 && y.0 <= x.1)
}

fn lies_in(a: &Cells, b: &Cells) -> bool {
    a.iter().zip(b).all(|(x, y)| y.0 <= x.0 && x.1 <= y.1)
}

/// A leaf that some point reaches: its node, its integers, its box, and the tests above it, each
/// with the side on which the leaf is.
struct Leaf {
    node: usize,
    values: Vec<i128>,
    cells: Cells,
    path: Vec<(usize, bool)>,
}

/// An instance, as its definitions read it.
struct Plain<'a> {
    model: &'a Model,
    trees: Vec<Vec<Leaf>>,
    free: Cells,
    sample: Cells,
    class: usize,
    classes: usize,
}

/// An open leaf of the tableau: its kind, its two boxes and, for a commitment child, the
/// counterexample that it carries, a leaf for each tree.
struct Open {
    kind: Kind,
    inner: Cells,
    outer: Cells,
    carries: Option<Vec<usize>>,
}

/// A box of the history.
struct Entry {
    cells: Cells,
    found: usize,
    closed: Option<usize>,
    certified: Option<usize>,
    /// Another box of the history strictly contains it.
    larger: bool,
}

/// The hash FNV-1a of a name and the generator SplitMix64, written again here.
fn seed(name: &str) -> u64 {
    name.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

fn is_mark(nodes: usize) -> bool {
    let digits = nodes.to_string();
    ["1", "2", "5"].contains(&&digits[..1]) && digits[1..].bytes().all(|d| d == b'0')
}

impl<'a> Plain<'a> {
    fn new(model: &'a Model) -> Plain<'a> {
        let free: Cells = model.thresholds.iter().map(|&last| (0, last)).collect();
        let sample: Cells = model.sample.iter().map(|&cell| (cell, cell)).collect();
        let trees = model.trees.iter().map(|tree| {
            let mut leaves = Vec::new();
            Plain::go_down(tree, 0, free.clone(), Vec::new(), &mut leaves);
            leaves.sort_by_key(|leaf| leaf.node);
            leaves
        });
        let trees: Vec<Vec<Leaf>> = trees.collect();
        let classes = model.class_count();
        let mut plain = Plain { model, trees, free, sample, class: 0, classes };
        plain.class = plain.vote(&plain.reach(&model.sample));
        plain
    }

    fn go_down(
        tree: &[Node],
        node: usize,
        cells: Cells,
        path: Vec<(usize, bool)>,
        leaves: &mut Vec<Leaf>,
    ) {
        match &tree[node] {
            Node::Leaf { values } => {
                leaves.push(Leaf { node, values: values.clone(), cells, path });
            }
            &Node::Test { feature: f, q, left, right } => {
                let (lo, hi) = cells[f];
                for (child, on_the_left, part) in
                    [(left, true, (lo, hi.min(q - 1))), (right, false, (lo.max(q), hi))]
                {
                    if part.0 <= part.1 {
                        let (mut cells, mut path) = (cells.clone(), path.clone());
                        cells[f] = part;
                        path.push((node, on_the_left));
                        Plain::go_down(tree, child, cells, path, leaves);
                    }
                }
            }
        }
    }

    /// The leaf that a cell vector reaches in each tree, by its place among the leaves of the tree.
    fn reach(&self, cells: &[usize]) -> Vec<usize> {
        let point: Cells = cells.iter().map(|&cell| (cell, cell)).collect();
        let of_tree =
            |leaves: &Vec<Leaf>| leaves.iter().position(|leaf| meets(&leaf.cells, &point));
        self.trees.iter().map(|leaves| of_tree(leaves).unwrap()).collect()
    }

    /// The least class with the greatest sum.
    fn vote(&self, leaves: &[usize]) -> usize {
        let sum = |class: usize| -> i128 {
            self.trees.iter().zip(leaves).map(|(tree, &leaf)| tree[leaf].values[class]).sum()
        };
        (0..self.classes).max_by_key(|&class| (sum(class), Reverse(class))).unwrap_or(0)
    }

    /// Whether all the leaves of a counterexample are in the profile of a box.
    fn holds(&self, b: &Cells, counterexample: &[usize]) -> bool {
        self.trees.iter().zip(counterexample).all(|(tree, &leaf)| meets(&tree[leaf].cells, b))
    }

    /// Whether every leaf in the profile of a box is in that of another.
    fn profile_lies_in(&self, a: &Cells, b: &Cells) -> bool {
        self.trees.iter().flatten().all(|leaf| !meets(&leaf.cells, a) || meets(&leaf.cells, b))
    }

    /// The search of a class in a box: the least cell vector of the first state all of whose points
    /// are solutions.
    fn search(&self, class: usize, b: &Cells) -> Option<Vec<usize>> {
        let beats = |sum: i128| sum > 0 || sum == 0 && class < self.class;
        let (mut largest, mut smallest) = (0, 0);
        let mut next: Option<(usize, Vec<usize>)> = None;
        for (number, tree) in self.trees.iter().enumerate() {
            let advantage = |leaf: usize| tree[leaf].values[class] - tree[leaf].values[self.class];
            let mut leaves: Vec<usize> =
                (0..tree.len()).filter(|&leaf| meets(&tree[leaf].cells, b)).collect();
            leaves.sort_by_key(|&leaf| (Reverse(advantage(leaf)), leaf));
            let (most, least) = (advantage(leaves[0]), advantage(leaves[leaves.len() - 1]));
            (largest, smallest) = (largest + most, smallest + least);
            if most > least && next.as_ref().is_none_or(|(_, fewest)| leaves.len() < fewest.len()) {
                next = Some((number, leaves));
            }
        }
        if !beats(largest) {
            return None;
        }
        if beats(smallest) {
            return Some(b.iter().map(|interval| interval.0).collect());
        }
        let (number, leaves) = next.expect("leaves that differ");
        leaves.into_iter().find_map(|leaf| {
            let cells = &self.trees[number][leaf].cells;
            let inside = b.iter().zip(cells).map(|(x, y)| (x.0.max(y.0), x.1.min(y.1))).collect();
            self.search(class, &inside)
        })
    }

    /// The oracle `branch`: the leaves of a point of the box that has another class.
    fn branch(&self, b: &Cells) -> Option<Vec<usize>> {
        let classes = (0..self.classes).filter(|&class| class != self.class);
        classes.into_iter().find_map(|class| self.search(class, b)).map(|cells| self.reach(&cells))
    }

    /// The oracle `enumerate`: the same, for the first of its points.
    fn enumerate(&self, b: &Cells) -> Option<Vec<usize>> {
        let mut leaves = common::cell_vectors(b).into_iter().map(|cells| self.reach(&cells));
        leaves.find(|leaves| self.vote(leaves) != self.class)
    }

    /// The answer of an oracle of the program, by the places of the leaves in their trees.
    fn told(&self, oracle: &mut dyn Oracle, b: &Cells) -> Option<Vec<usize>> {
        let leaves = oracle.ask(self.model, &cell_box(b))?;
        let place = |(tree, &leaf): (usize, &usize)| {
            self.trees[tree].iter().position(|l| l.node == self.model.leaves[leaf].node).unwrap()
        };
        Some(leaves.iter().enumerate().map(place).collect())
    }

    /// The split of a corridor with a counterexample: the feature and the number of the threshold,
    /// and whether the inner box is above it.
    fn threshold(&self, inner: &Cells, counterexample: &[usize]) -> (usize, usize, bool) {
        // the leaf outside the profile of the inner box, in the tree of least index
        let mut leaves = self.trees.iter().zip(counterexample).enumerate();
        let (tree, (of_tree, &leaf)) =
            leaves.find(|(_, (tree, &leaf))| !meets(&tree[leaf].cells, inner)).unwrap();
        // going up from it, the first node below which a leaf of the profile lies
        for &(node, on_the_left) in of_tree[leaf].path.iter().rev() {
            let below = |other: &&Leaf| other.path.iter().any(|&(above, _)| above == node);
            if of_tree.iter().filter(below).any(|other| meets(&other.cells, inner)) {
                let Node::Test { feature, q, .. } = self.model.trees[tree][node] else {
                    panic!("a leaf above a leaf");
                };
                return (feature, q, on_the_left);
            }
        }
        panic!("the profile has a leaf below the root");
    }

    /// The run, with the oracle `ask`: the line of the program and the steps.
    fn run(
        &self,
        options: &Options,
        name: &str,
        ask: &mut dyn FnMut(&Cells) -> Option<Vec<usize>>,
    ) -> (String, Vec<Step>) {
        let mut draws = Draws(seed(&self.model.id));
        // the leaf that is decided next is the last
        let mut open = vec![Open {
            kind: Kind::Root,
            inner: self.sample.clone(),
            outer: self.free.clone(),
            carries: None,
        }];
        let mut known: Vec<Vec<usize>> = Vec::new();
        let mut history: Vec<Entry> = Vec::new();
        let (mut steps, mut progress) = (Vec::new(), Vec::new());
        let (mut questions, mut closed_with_reason) = (0, 0);
        while steps.len() < options.budget {
            let Some(v) = open.pop() else { break };
            let node = steps.len() + 1;
            let mut asked = false;
            let mut question = |b: &Cells, known: &mut Vec<Vec<usize>>| {
                (asked, questions) = (true, questions + 1);
                let answer = ask(b);
                known.extend(answer.clone());
                answer
            };

            // The rule, the box that enters the history with a closed leaf or with a split, and the
            // counterexample of the split.
            let (rule, entering, with) = if let Some(carried) = &v.carries {
                let spared = options.memory && known.iter().any(|k| self.holds(&v.inner, k));
                if spared || question(&v.inner, &mut known).is_some() {
                    (Rule::Empty, None, None)
                } else {
                    (Rule::Split, Some(&v.inner), Some(carried.clone()))
                }
            } else {
                let spared = v.inner == v.outer
                    || options.memory
                        && history.iter().any(|e| self.profile_lies_in(&v.outer, &e.cells));
                match if spared { None } else { question(&v.outer, &mut known) } {
                    None => (Rule::Reason, Some(&v.outer), None),
                    returned => (Rule::Split, None, returned),
                }
            };

            if let Some(cells) = entering {
                let at = history.iter().position(|e| &e.cells == cells).unwrap_or_else(|| {
                    let mut larger = false;
                    for e in &mut history {
                        larger |= lies_in(cells, &e.cells);
                        e.larger |= lies_in(&e.cells, cells);
                    }
                    let cells = cells.clone();
                    history.push(Entry {
                        cells,
                        found: node,
                        closed: None,
                        certified: None,
                        larger,
                    });
                    history.len() - 1
                });
                if rule == Rule::Reason {
                    history[at].closed = Some(node);
                    closed_with_reason += 1;
                }
            }

            let split = with.map(|counterexample| {
                let (f, q, above) = self.threshold(&v.inner, &counterexample);
                let (mut inner, mut outer) = (v.inner.clone(), v.outer.clone());
                if above {
                    (inner[f].0, outer[f].0) = (q - 1, q);
                } else {
                    (inner[f].1, outer[f].1) = (q, q - 1);
                }
                let renunciation =
                    Open { kind: Kind::Renunciation, inner: v.inner.clone(), outer, carries: None };
                let commitment_child = !self.holds(&inner, &counterexample);
                let nodes = self.trees.iter().zip(&counterexample).map(|(t, &l)| t[l].node);
                let step =
                    SplitStep { counterexample: nodes.collect(), feature: f, q, commitment_child };
                open.push(renunciation);
                if commitment_child {
                    let commitment = Open {
                        kind: Kind::Commitment,
                        inner,
                        outer: v.outer.clone(),
                        carries: Some(counterexample),
                    };
                    open.push(commitment);
                    let commitment_first = match options.order {
                        Order::Commitment => true,
                        Order::Renunciation => false,
                        Order::Drawn => draws.next() & 1 == 0,
                    };
                    if !commitment_first {
                        let last = open.len() - 1;
                        open.swap(last - 1, last);
                    }
                }
                step
            });
            let (inner, outer) = (cell_box(&v.inner), cell_box(&v.outer));
            steps.push(Step { kind: v.kind, inner, outer, asked, rule, split });

            // The certificate, on every box of the history: (a) no other box of the history strictly
            // contains it, (b) the outer box of no open leaf contains it.
            for entry in &mut history {
                let holds =
                    !entry.larger && !open.iter().any(|leaf| lies_in(&entry.cells, &leaf.outer));
                assert!(holds || entry.certified.is_none(), "a certificate is lost");
                if holds && entry.certified.is_none() {
                    entry.certified = Some(node);
                }
            }
            if is_mark(node) {
                let maximal = history.iter().filter(|e| !e.larger).count();
                let certified = history.iter().filter(|e| e.certified.is_some()).count();
                progress.push(format!("[{node},{maximal},{certified}]"));
            }
        }

        // The end, or the exact test on every maximal box that is not certified.
        let ended = open.is_empty();
        let mut tested = 0;
        let mut maximal = Vec::new();
        for entry in history.iter().filter(|e| !e.larger) {
            let intervals: Vec<String> =
                entry.cells.iter().map(|(lo, hi)| format!("[{lo},{hi}]")).collect();
            let node = |node: Option<usize>| node.map_or("null".to_string(), |n| n.to_string());
            let mut text = format!(
                "{{\"box\":[{}],\"found\":{},\"closed\":{},\"certified\":{}",
                intervals.join(","),
                entry.found,
                node(entry.closed),
                node(entry.certified)
            );
            if entry.certified.is_none() {
                assert!(!ended, "a maximal box of the history that is not certified at the end");
                let mut extensions = Vec::new();
                for (f, &(lo, hi)) in entry.cells.iter().enumerate() {
                    let lower = (lo > 0).then(|| (lo - 1, hi));
                    let upper = (hi < self.free[f].1).then_some((lo, hi + 1));
                    for interval in [lower, upper].into_iter().flatten() {
                        let mut wider = entry.cells.clone();
                        wider[f] = interval;
                        extensions.push(wider);
                    }
                }
                let first = extensions.iter().position(|wider| ask(wider).is_none());
                tested += first.map_or(extensions.len(), |place| place + 1);
                text += &format!(",\"exact\":{}", first.is_none());
            }
            maximal.push(text + "}");
        }

        let drawn = options.order == Order::Drawn;
        let seed = format!(",\"seed\":\"{:016x}\"", seed(&self.model.id));
        let order = format!("{:?}", options.order).to_lowercase();
        let mut line = format!(
            "{{\"instance\":\"{}\",\"order\":\"{order}\",\"oracle\":\"{name}\",\"memory\":{},\
             \"budget\":{}{},\"M\":{},\"ended\":{ended},\"nodes\":{},\"questions\":{questions},\
             \"closed_with_reason\":{closed_with_reason},\"maximal\":[{}]",
            self.model.id,
            options.memory,
            options.budget,
            if drawn { seed.as_str() } else { "" },
            self.free.iter().map(|interval| interval.1).sum::<usize>(),
            steps.len(),
            maximal.join(",")
        );
        if !ended {
            line += &format!(",\"progress\":[{}],\"exact_questions\":{tested}", progress.join(","));
        }
        (line + "}", steps)
    }
}

/// The line of the program and its steps.
fn program(
    model: &Model,
    oracle: &mut dyn Oracle,
    name: &str,
    options: &Options,
) -> (String, Vec<Step>) {
    let mut steps = Vec::new();
    let mut outcome = run(model, oracle, options, Some(&mut steps)).unwrap();
    if !outcome.ended {
        exact_test(model, oracle, &mut outcome).unwrap();
    }
    let line = run_line(model, name, options, &outcome);
    (line.trim_end().to_string(), steps)
}

/// The two lines and the two lists of steps must be the same. Gives whether the run ended.
fn same(plain: (String, Vec<Step>), program: (String, Vec<Step>), at: &str) -> bool {
    for (number, (a, b)) in plain.1.iter().zip(&program.1).enumerate() {
        assert_eq!(format!("{a:?}"), format!("{b:?}"), "{at}: the step {}", number + 1);
    }
    assert_eq!(plain.0, program.0, "{at}");
    plain.0.contains("\"ended\":true")
}

#[test]
fn on_the_small_instances() {
    let (mut runs, mut stopped) = (0, 0);
    for family in FAMILIES {
        for (place, model) in instances(family).iter().enumerate() {
            let plain = Plain::new(model);
            // helped from the first state of each search, and after the hundred of the paper
            let mut oracles = [Branch::with_limit(Some(0)), Branch::new()];
            for order in ORDERS {
                for (budget, memory) in [(common::BUDGET, true), (3, true), (6, place % 2 == 0)] {
                    let options = Options { order, memory, budget };
                    let expected = plain.run(&options, "branch", &mut |b| plain.branch(b));
                    let got = program(model, &mut oracles[runs % 2], "branch", &options);
                    stopped +=
                        usize::from(!same(expected, got, &format!("{} {order:?}", model.id)));
                    runs += 1;
                }
                let options = Options { order, memory: true, budget: 5 };
                let expected = plain.run(&options, "enumerate", &mut |b| plain.enumerate(b));
                let got = program(model, &mut Enumerate, "enumerate", &options);
                same(expected, got, &format!("{} {order:?} by enumeration", model.id));
            }
        }
    }
    println!("{runs} runs with the oracle by branch and bound, {stopped} of them stopped");
    assert!(runs == 5_429 * 3 * 3 && stopped > 5_000);
}

#[test]
fn on_forests_drawn_at_random() {
    let mut draws = Draws(20_261_227);
    let (mut runs, mut stopped, mut wide) = (0, 0, 0);
    for number in 0..700 {
        let forest = Forest::draw(&mut draws);
        let sample: Vec<usize> =
            forest.thresholds.iter().map(|&last| draws.between(0, last)).collect();
        let model = forest.instance(&format!("random-{number}"), &sample);
        let plain = Plain::new(&model);
        wide += usize::from(matches!(forest.leaves, Leaves::Wide(_)));
        assert_eq!(model.narrow, !matches!(forest.leaves, Leaves::Wide(_)));
        let mut oracles = [Branch::with_limit(Some(0)), Branch::with_limit(Some(2)), Branch::new()];
        for order in ORDERS {
            for budget in [1_000_000, 5, 30, 100] {
                let options = Options { order, memory: true, budget };
                let expected = plain.run(&options, "branch", &mut |b| plain.branch(b));
                let got = program(&model, &mut oracles[runs % 3], "branch", &options);
                stopped += usize::from(!same(expected, got, &format!("{} {order:?}", model.id)));
                runs += 1;
            }
        }
    }
    println!("{runs} runs, {stopped} of them stopped; {wide} forests beyond 64 bits");
    assert!(stopped > 1_000 && wide > 100, "{stopped} {wide}");
}

#[test]
fn on_the_smallest_trained_ensembles() {
    // The ensembles of 20 trees or rounds of depth 3 on three datasets, of the three kinds, on four
    // samples: every search is made again in the plain way. The runs go on to their end, or to 600
    // nodes.
    let (mut runs, mut stopped) = (0, 0);
    for ensemble in ["haberman", "iris", "lupus"].iter().flat_map(|dataset| {
        ["hard", "soft", "boosted"].map(|kind| format!("{dataset}.{kind}.3.20"))
    }) {
        for model in trained(&ensemble, 4) {
            let plain = Plain::new(&model);
            let mut oracles = [Branch::with_limit(Some(0)), Branch::new()];
            for order in ORDERS {
                let options = Options { order, memory: true, budget: 600 };
                let expected = plain.run(&options, "branch", &mut |b| plain.branch(b));
                let got = program(&model, &mut oracles[runs % 2], "branch", &options);
                stopped += usize::from(!same(expected, got, &format!("{} {order:?}", model.id)));
                runs += 1;
            }
        }
    }
    println!("{runs} runs, {stopped} of them stopped");
    assert!(runs == 108 && stopped > 0);
}

#[test]
fn on_ensembles_of_every_dataset() {
    // One ensemble of 20 trees or rounds for each dataset, the nine trainings in turn, with its
    // first sample. The search of the plain run is that of the program with nothing that helps it,
    // which the tests above compare with the plain one: here the memory, the certificate and the
    // exact test are made again in the plain way.
    let mut ensembles = descriptions();
    ensembles.retain(|e| number(e, "size") == 20);
    let (mut runs, mut stopped) = (0, 0);
    for (place, of_dataset) in ensembles.chunks(9).enumerate() {
        let ensemble = &of_dataset[place % 9];
        for model in trained(text(ensemble, "ensemble"), 1) {
            let plain = Plain::new(&model);
            let mut alone = Branch::with_limit(None);
            for order in ORDERS {
                let options = Options { order, memory: true, budget: 200 };
                let expected = plain.run(&options, "branch", &mut |b| plain.told(&mut alone, b));
                let got = program(&model, &mut Branch::new(), "branch", &options);
                stopped += usize::from(!same(expected, got, &format!("{} {order:?}", model.id)));
                runs += 1;
            }
        }
    }
    println!("{runs} runs, {stopped} of them stopped");
    assert!(runs == 99 && stopped > 50);
}
