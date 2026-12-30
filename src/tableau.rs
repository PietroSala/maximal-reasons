//! The tableau of the paper with its memory, and the certificate of maximality, tested after every
//! node.
//!
//! A run decides one open leaf at a time; its clock is the number of the nodes decided. What it
//! checks on the way, and when it stops with an error, is section 7 of `docs/SPEC.md`.

use std::collections::HashMap;

use crate::bits::{Bits, Table};
use crate::learnt::{Columns, Frame, Regions};
use crate::model::{CellBox, Model, Node};
use crate::oracle::Oracle;

/// The child that is decided first when a split gives two. The run comes back to the other when no
/// leaf is open below the first.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Order {
    Commitment,
    Renunciation,
    /// A child drawn at random, with a seed for each instance (see `seed`).
    Drawn,
}

pub struct Options {
    pub order: Order,
    /// The two tests of the memory before a question.
    pub memory: bool,
    /// The run stops after this number of nodes, if it has not ended before.
    pub budget: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Root,
    Commitment,
    Renunciation,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Rule {
    Reason,
    Empty,
    Split,
}

/// An open leaf: a corridor, that is, an inner box inside an outer box; a commitment child
/// carries a counterexample, kept by its place in the memory.
#[derive(Clone, Debug)]
pub struct OpenLeaf {
    pub kind: Kind,
    pub inner: CellBox,
    pub outer: CellBox,
    carries: Option<usize>,
}

/// What a run did at one node.
#[derive(Clone, Debug)]
pub struct Step {
    pub kind: Kind,
    pub inner: CellBox,
    pub outer: CellBox,
    /// Whether the oracle was asked.
    pub asked: bool,
    pub rule: Rule,
    pub split: Option<SplitStep>,
}

#[derive(Clone, Debug)]
pub struct SplitStep {
    /// The counterexample of the split: the node of its leaf in each tree.
    pub counterexample: Vec<usize>,
    /// The threshold of the split: its feature and its number, from 1.
    pub feature: usize,
    pub q: usize,
    /// Whether the commitment child was created.
    pub commitment_child: bool,
}

/// A maximal box of the history, with the nodes at which it was found, at which a leaf was
/// closed with it, and at which it was certified maximal.
#[derive(Clone, Debug)]
pub struct Maximal {
    pub cells: CellBox,
    pub found: usize,
    pub closed: Option<usize>,
    pub certified: Option<usize>,
    /// For a box that is not certified, after the exact test: whether it is a maximal reason.
    pub exact: Option<bool>,
}

pub struct Outcome {
    /// No leaf is open: the enumeration is complete.
    pub ended: bool,
    pub nodes: usize,
    pub questions: usize,
    pub closed_with_reason: usize,
    /// The maximal boxes of the history, in the order in which they were found.
    pub maximal: Vec<Maximal>,
    /// After 1, 2, 5, 10, 20, 50, ... nodes: the maximal boxes of the history at that moment,
    /// and how many of them are certified.
    pub progress: Vec<(usize, usize, usize)>,
    /// The questions of the exact test, if it was made: they are not questions of the run.
    pub exact_questions: Option<usize>,
    /// The counterexamples that the run knows at its end, for the exact test.
    counterexamples: Counterexamples,
}

/// The seed of an instance for the order `drawn`: the hash FNV-1a, on 64 bits, of its name.
pub fn seed(name: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in name.bytes() {
        hash = (hash ^ byte as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// The generator SplitMix64.
struct Draws(u64);

impl Draws {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// A box of the history.
struct Found {
    /// The box: empty once a box of the history is larger, for nothing reads it then.
    cells: CellBox,
    found: usize,
    closed: Option<usize>,
    certified: Option<usize>,
    /// Another box of the history strictly contains this one: condition (a) fails for good.
    larger: bool,
}

/// What `branch` did to a leaf.
struct Decision {
    asked: bool,
    rule: Rule,
    /// At a split: the counterexample, the feature and the number of the threshold.
    split: Option<(usize, usize, usize)>,
    renunciation: Option<OpenLeaf>,
    commitment: Option<OpenLeaf>,
}

impl Decision {
    fn closed(rule: Rule, asked: bool) -> Decision {
        Decision { asked, rule, split: None, renunciation: None, commitment: None }
    }
}

/// The boxes of some counterexamples. The points that reach the leaves of a counterexample are a
/// box, and no point is in the boxes of two: the box is as good as the leaves to know it again.
struct Counterexamples {
    frame: Frame,
    boxes: Regions,
}

impl Counterexamples {
    fn new(model: &Model) -> Counterexamples {
        let frame = Frame::new(model);
        // no counterexample is ever forgotten: the questions of a run depend on them
        Counterexamples { boxes: Regions::all(&frame), frame }
    }

    /// Whether one of them lies in a box: some point of the box reaches its leaves.
    fn any_in(&mut self, b: &CellBox) -> bool {
        let ends: Vec<u16> = self.frame.ends(&b.lo, &b.hi).collect();
        self.boxes.any_meets(&ends)
    }

    /// The ends of the box of a counterexample, given by its leaves.
    fn ends(&self, model: &Model, leaves: &[usize]) -> Vec<u16> {
        let mut common = model.free_box();
        model.meet(leaves, &mut common);
        self.frame.ends(&common.lo, &common.hi).collect()
    }
}

/// What a node has changed in the maximal boxes of the history, for whoever follows a run while it
/// goes, as the page of `web/` does. A box is named by its place in the history.
pub enum Change {
    /// A box is found, and no other box of the history contains it.
    Found(usize, CellBox),
    /// A larger box is found, and this one is maximal no more.
    Replaced(usize),
    /// The box is certified maximal.
    Certified(usize),
}

/// A run that is asked for one node at a time: `run` asks for them all.
pub struct Run<'a> {
    model: &'a Model,
    options: &'a Options,
    /// The memory: the counterexamples that the oracle has returned, one leaf for each tree, and
    /// the history.
    known: Vec<Vec<usize>>,
    known_at: HashMap<Vec<u16>, usize>,
    history: Vec<Found>,
    history_at: HashMap<Bits, usize>,
    /// The places of the maximal boxes of the history, those that no other box of the history
    /// strictly contains. A box that is not one of them has a larger one among them: the tests
    /// of the memory and of the certificate go over these boxes only, and give what they would
    /// give on the whole history.
    maximal: Vec<usize>,
    /// What the tests go over: the boxes of the counterexamples of the memory; and, in the order of
    /// `maximal`, the thresholds that the maximal boxes cross and their profiles.
    counterexamples: Counterexamples,
    crossed: Table,
    profiles: Table,
    /// The open leaves, the oldest first, but the one that is decided next.
    open: Vec<OpenLeaf>,
    /// The boxes that wait for a leaf, for each leaf of `open` and for the one that is decided
    /// next. A maximal box of the history that is not certified waits for the oldest open leaf
    /// whose outer box contains it. The leaves opened after that one, and those below them, are
    /// all decided before it: so condition (b) can hold only when that leaf is decided.
    waiting: Vec<Vec<usize>>,
    waiting_for_next: Vec<usize>,
    /// The open leaf that is decided next: when a leaf closes, the newest of those left open; when
    /// it is split, one of its children, and the other is left open. There is none at the end.
    next: Option<OpenLeaf>,
    draws: Draws,
    pub nodes: usize,
    pub questions: usize,
    closed_with_reason: usize,
    certified: usize,
    progress: Vec<(usize, usize, usize)>,
    /// If the run is followed: what its nodes have changed, each with the number of the node.
    pub changes: Option<Vec<(usize, Change)>>,
}

/// 1, 2, 5, 10, 20, 50, 100, ...
fn is_mark(nodes: usize) -> bool {
    let mut power = 1;
    while power * 10 <= nodes {
        power *= 10;
    }
    nodes == power || nodes == 2 * power || nodes == 5 * power
}

/// The space of a corridor: the thresholds that its outer box crosses and its inner box does not.
fn space(v: &OpenLeaf) -> usize {
    v.outer.crossings() - v.inner.crossings()
}

/// Runs the tableau on one instance. If `trace` is given, it receives one step for each node.
pub fn run(
    model: &Model,
    oracle: &mut dyn Oracle,
    options: &Options,
    mut trace: Option<&mut Vec<Step>>,
) -> Result<Outcome, String> {
    let mut run = Run::new(model, options);
    while run.nodes < options.budget && run.decide(oracle, trace.as_deref_mut())? {}
    run.end()
}

impl<'a> Run<'a> {
    /// A run that has decided no node: its open leaf is the root.
    pub fn new(model: &'a Model, options: &'a Options) -> Run<'a> {
        let root = OpenLeaf {
            kind: Kind::Root,
            inner: model.sample_box(),
            outer: model.free_box(),
            carries: None,
        };
        Run {
            model,
            options,
            known: Vec::new(),
            known_at: HashMap::new(),
            history: Vec::new(),
            history_at: HashMap::new(),
            maximal: Vec::new(),
            counterexamples: Counterexamples::new(model),
            crossed: Table::new(model.threshold_count()),
            profiles: Table::new(model.leaves.len()),
            open: Vec::new(),
            waiting: Vec::new(),
            waiting_for_next: Vec::new(),
            next: Some(root),
            draws: Draws(seed(&model.id)),
            nodes: 0,
            questions: 0,
            closed_with_reason: 0,
            certified: 0,
            progress: Vec::new(),
            changes: None,
        }
    }

    /// Decides one open leaf. Gives `false`, and does nothing, if none is open: the run has ended.
    pub fn decide(
        &mut self,
        oracle: &mut dyn Oracle,
        trace: Option<&mut Vec<Step>>,
    ) -> Result<bool, String> {
        let model = self.model;
        let Some(v) = self.next.take() else {
            return Ok(false);
        };
        self.nodes += 1;
        let decision = self.branch(&v, oracle)?;
        let commitment_first = match self.options.order {
            _ if decision.renunciation.is_none() || decision.commitment.is_none() => false,
            Order::Commitment => true,
            Order::Renunciation => false,
            Order::Drawn => self.draws.next() & 1 == 0,
        };
        let for_other = self.certify(&v, &decision, commitment_first)?;
        if is_mark(self.nodes) {
            self.progress.push((self.nodes, self.maximal.len(), self.certified));
        }
        if let Some(steps) = trace {
            let split = decision.split.map(|(kappa, feature, q)| SplitStep {
                counterexample: self.known[kappa].iter().map(|&l| model.leaves[l].node).collect(),
                feature,
                q,
                commitment_child: decision.commitment.is_some(),
            });
            steps.push(Step {
                kind: v.kind,
                inner: v.inner.clone(),
                outer: v.outer.clone(),
                asked: decision.asked,
                rule: decision.rule,
                split,
            });
        }
        self.next = match (decision.renunciation, decision.commitment) {
            (None, _) => {
                self.waiting_for_next = self.waiting.pop().unwrap_or_default();
                self.open.pop()
            }
            (Some(renunciation), None) => Some(renunciation),
            (Some(renunciation), Some(commitment)) => {
                let (first, other) = if commitment_first {
                    (commitment, renunciation)
                } else {
                    (renunciation, commitment)
                };
                self.open.push(other);
                self.waiting.push(for_other);
                Some(first)
            }
        };
        Ok(true)
    }

    /// Decides the open leaf `v` with at most one question: the procedure Branch of the paper.
    fn branch(&mut self, v: &OpenLeaf, oracle: &mut dyn Oracle) -> Result<Decision, String> {
        let model = self.model;
        if let Some(carried) = v.carries {
            // A commitment child: its inner box is new.
            if self.options.memory && self.counterexamples.any_in(&v.inner) {
                return Ok(Decision::closed(Rule::Empty, false));
            }
            if self.ask(oracle, &v.inner)?.is_some() {
                return Ok(Decision::closed(Rule::Empty, true));
            }
            // The inner box is a reason: it is found, and the child is split with the
            // counterexample that it carries.
            self.find(&v.inner, false)?;
            self.split(v, carried)
        } else {
            // The root or a renunciation child: its outer box is new.
            if v.inner == v.outer {
                self.find(&v.outer, true)?;
                return Ok(Decision::closed(Rule::Reason, false));
            }
            if self.options.memory && self.profiles.any_around(&model.profile(&v.outer)) {
                self.find(&v.outer, true)?;
                return Ok(Decision::closed(Rule::Reason, false));
            }
            match self.ask(oracle, &v.outer)? {
                None => {
                    self.find(&v.outer, true)?;
                    Ok(Decision::closed(Rule::Reason, true))
                }
                Some(returned) => self.split(v, returned),
            }
        }
    }

    /// One question. A counterexample that the oracle returns enters the memory; the answer is
    /// its place there.
    fn ask(&mut self, oracle: &mut dyn Oracle, b: &CellBox) -> Result<Option<usize>, String> {
        self.questions += 1;
        let Some(leaves) = oracle.ask(self.model, b) else {
            return Ok(None);
        };
        if !self.model.is_counterexample_in(&leaves, b) {
            return Err(
                "the oracle returned leaves that are not a counterexample in the box".to_string()
            );
        }
        let ends = self.counterexamples.ends(self.model, &leaves);
        if let Some(&place) = self.known_at.get(&ends) {
            return Ok(Some(place));
        }
        self.counterexamples.boxes.push(&ends);
        self.known_at.insert(ends, self.known.len());
        self.known.push(leaves);
        Ok(Some(self.known.len() - 1))
    }

    /// The rule (Split) on `v` with the counterexample at `kappa`. The threshold is that of the
    /// lemma on the node of the split, for the leaf of the counterexample outside the profile
    /// of the inner box in the tree of least index.
    fn split(&self, v: &OpenLeaf, kappa: usize) -> Result<Decision, String> {
        let model = self.model;
        let counterexample = &self.known[kappa];
        let profile = model.profile(&v.inner);
        let Some(&outside) = counterexample.iter().find(|&&leaf| !profile.contains(leaf)) else {
            return Err("a split with a counterexample that lies in the inner box".to_string());
        };
        let leaf = &model.leaves[outside];

        // Going up from the leaf, `u` is the first node below which there is a leaf of the
        // profile of the inner box: going down from the root towards the leaf, it is the last
        // node at which a point of the inner box arrives. `arriving` holds these points.
        let mut arriving = v.inner.clone();
        let mut u = None;
        for &(node, left) in &leaf.path {
            let Node::Test { feature: f, q, .. } = model.trees[leaf.tree][node] else {
                return Err("a leaf on the path to a leaf".to_string());
            };
            let goes_on = if left { arriving.lo[f] < q } else { arriving.hi[f] >= q };
            if !goes_on {
                u = Some((f, q, left));
                break;
            }
            if left {
                arriving.hi[f] = arriving.hi[f].min(q - 1);
            } else {
                arriving.lo[f] = arriving.lo[f].max(q);
            }
        }
        let Some((f, q, left)) = u else {
            return Err("no node of the split on the path to the leaf".to_string());
        };

        // The inner box is above the threshold if the leaf is on the left of `u`, and below it
        // otherwise. `inner` becomes the least box that contains it and crosses the threshold,
        // `outer` the largest box in the outer box that contains it and does not cross it.
        let mut inner = v.inner.clone();
        let mut outer = v.outer.clone();
        if left {
            inner.lo[f] = q - 1;
            outer.lo[f] = q;
        } else {
            inner.hi[f] = q;
            outer.hi[f] = q - 1;
        }
        let renunciation =
            OpenLeaf { kind: Kind::Renunciation, inner: v.inner.clone(), outer, carries: None };
        // The commitment child is created only if the counterexample does not lie in its inner box.
        let reached = model.profile(&inner);
        let commitment = if counterexample.iter().all(|&leaf| reached.contains(leaf)) {
            None
        } else {
            Some(OpenLeaf {
                kind: Kind::Commitment,
                inner,
                outer: v.outer.clone(),
                carries: Some(kappa),
            })
        };

        // The guard: a child is a corridor with less space than its parent.
        for child in [Some(&renunciation), commitment.as_ref()].into_iter().flatten() {
            let corridor = model.sample_box().lies_in(&child.inner)
                && child.inner.lies_in(&child.outer)
                && child.outer.lies_in(&model.free_box());
            if !corridor || space(child) >= space(v) {
                return Err(format!(
                    "guard: at node {} the {:?} child does not have less space than its parent",
                    self.nodes, child.kind
                ));
            }
        }
        Ok(Decision {
            asked: true,
            rule: Rule::Split,
            split: Some((kappa, f, q)),
            renunciation: Some(renunciation),
            commitment,
        })
    }

    /// The box `b` enters the history: it is the outer box of the leaf that is being decided,
    /// closed with a reason, or the inner box of that leaf, a commitment child that is split.
    fn find(&mut self, b: &CellBox, closed: bool) -> Result<(), String> {
        let crossed = self.model.crossed(b);
        let place = match self.history_at.get(&crossed) {
            Some(&place) => place,
            None => {
                // (a): is a box of the history larger than the new one? If one is, a maximal one
                // is. If none is, the new box is maximal, and the maximal boxes that it strictly
                // contains are maximal no more. No box of the history crosses the same
                // thresholds, so a set that lies in the other is smaller.
                let larger = self.crossed.any_around(&crossed);
                let place = self.history.len();
                if !larger {
                    // from the last: a box that goes out leaves its place to the last one
                    for at in self.crossed.all_inside(&crossed).into_iter().rev() {
                        self.crossed.swap_remove(at);
                        self.profiles.swap_remove(at);
                        let smaller = self.maximal.swap_remove(at);
                        let other = &mut self.history[smaller];
                        // Check 2: a certified box is maximal for good.
                        if other.certified.is_some() {
                            return Err(format!(
                                "check 2: at node {} a certified box has lost its certificate",
                                self.nodes
                            ));
                        }
                        other.larger = true;
                        other.cells = CellBox { lo: Vec::new(), hi: Vec::new() };
                        if let Some(changes) = &mut self.changes {
                            changes.push((self.nodes, Change::Replaced(smaller)));
                        }
                    }
                    if let Some(changes) = &mut self.changes {
                        changes.push((self.nodes, Change::Found(place, b.clone())));
                    }
                    self.maximal.push(place);
                    self.crossed.push(&crossed);
                    self.profiles.push(&self.model.profile(b));
                    // (b): the open leaves are those of `open`, the oldest first, and the one that
                    // is being decided, whose outer box contains the new one.
                    match self.open.iter().position(|w| b.lies_in(&w.outer)) {
                        Some(oldest) => self.waiting[oldest].push(place),
                        None => self.waiting_for_next.push(place),
                    }
                }
                self.history_at.insert(crossed, place);
                self.history.push(Found {
                    cells: if larger {
                        CellBox { lo: Vec::new(), hi: Vec::new() }
                    } else {
                        b.clone()
                    },
                    found: self.nodes,
                    closed: None,
                    certified: None,
                    larger,
                });
                place
            }
        };
        if closed {
            self.history[place].closed = Some(self.nodes);
            self.closed_with_reason += 1;
        }
        Ok(())
    }

    /// After the node `v`: the open leaves have changed. A box is certified maximal when (a) no
    /// other box of the history strictly contains it and (b) the outer box of no open leaf
    /// contains it. The boxes that waited for `v` are in the outer box of no older leaf: each of
    /// them now waits for a child of `v`, for the one that is left open if its outer box contains
    /// it, or it is certified. No other box has lost an open leaf that contains it and has none
    /// left. Gives the boxes that wait for the child that is left open.
    fn certify(
        &mut self,
        v: &OpenLeaf,
        decision: &Decision,
        commitment_first: bool,
    ) -> Result<Vec<usize>, String> {
        let model = self.model;
        let node = self.nodes;
        let m = model.threshold_count();

        // The child that is decided next, and the one that is left open.
        let (first, other) = match (decision.renunciation.as_ref(), decision.commitment.as_ref()) {
            (Some(r), Some(c)) if commitment_first => (Some(c), Some(r)),
            (Some(r), Some(c)) => (Some(r), Some(c)),
            (one, _) => (one, None),
        };
        let by_commitment = self.options.order == Order::Commitment;
        let (mut for_first, mut for_other) = (Vec::new(), Vec::new());
        for place in std::mem::take(&mut self.waiting_for_next) {
            let found = &mut self.history[place];
            if found.larger {
                continue;
            }
            if other.is_some_and(|w| found.cells.lies_in(&w.outer)) {
                for_other.push(place);
                continue;
            }
            if first.is_some_and(|w| found.cells.lies_in(&w.outer)) {
                for_first.push(place);
                continue;
            }
            found.certified = Some(node);
            self.certified += 1;
            if let Some(changes) = &mut self.changes {
                changes.push((node, Change::Certified(place)));
            }
            // Check 4, the proposition on the delay of a certificate: with the commitment child
            // decided first, a box is certified at the node that closes with it and, if M >= 1, at
            // most 2M - 2 nodes after the node that found it.
            if by_commitment && found.closed != Some(node) {
                return Err(format!(
                    "check 4: at node {node} a box is certified, and the node does not close with it"
                ));
            }
            if by_commitment && m >= 1 && node - found.found > 2 * m - 2 {
                return Err(format!(
                    "check 4: at node {node} a box found at node {} is certified, more than \
                     2M - 2 = {} nodes later",
                    found.found,
                    2 * m - 2
                ));
            }
        }
        self.waiting_for_next = for_first;

        // Check 3, the proposition on the first certificate: with the commitment child decided
        // first and M >= 1, the first leaf closed with a reason certifies its box, within 2M nodes
        // and 2M - 1 questions.
        if by_commitment && m >= 1 {
            if decision.rule == Rule::Reason && self.closed_with_reason == 1 {
                let closed_on = &self.history[self.history_at[&model.crossed(&v.outer)]];
                if closed_on.certified != Some(node)
                    || self.certified != 1
                    || self.questions > 2 * m - 1
                {
                    return Err(format!(
                        "check 3: at node {node} the first leaf closed with a reason is not the first \
                         certificate, within 2M - 1 questions"
                    ));
                }
            }
            if node >= 2 * m && self.certified == 0 {
                return Err(format!("check 3: no certificate within 2M = {} nodes", 2 * m));
            }
        }
        Ok(for_other)
    }

    /// No leaf is open: the enumeration is complete.
    pub fn ended(&self) -> bool {
        self.next.is_none()
    }

    /// The end of the run or, if a leaf is open, its stop after the nodes that it has decided.
    pub fn end(self) -> Result<Outcome, String> {
        let ended = self.ended();
        // Check 1: every certified box is a maximal box of the history and, when the run has
        // ended, every maximal box of the history is certified.
        for found in &self.history {
            if found.certified.is_some() && found.larger {
                return Err("check 1: a certified box is not maximal in the history".to_string());
            }
            if ended && found.certified.is_none() && !found.larger {
                return Err(
                    "check 1: at the end a maximal box of the history is not certified".to_string()
                );
            }
        }
        let maximal = self
            .history
            .into_iter()
            .filter(|found| !found.larger)
            .map(|found| Maximal {
                cells: found.cells,
                found: found.found,
                closed: found.closed,
                certified: found.certified,
                exact: None,
            })
            .collect();
        Ok(Outcome {
            ended,
            nodes: self.nodes,
            questions: self.questions,
            closed_with_reason: self.closed_with_reason,
            maximal,
            progress: self.progress,
            exact_questions: None,
            counterexamples: self.counterexamples,
        })
    }
}

/// The exact test of maximality, after a run that has stopped at its budget. The boxes that the
/// run has found and not certified are reasons, and the run does not know which of them are
/// maximal. A reason is maximal exactly when none of its extensions by one cell is a reason: the
/// extensions of each of these boxes are asked, feature by feature, the lower end before the upper
/// one, until one of them is a reason. These questions are counted apart from those of the run.
///
/// The box is a reason, so a counterexample in an extension lies among the points that this adds:
/// the question is about them. The oracle answers it if none of the counterexamples known so far,
/// from the run and from this test, lies there.
pub fn exact_test(
    model: &Model,
    oracle: &mut dyn Oracle,
    outcome: &mut Outcome,
) -> Result<(), String> {
    let known = &outcome.counterexamples;
    let mut boxes = Columns::new(&known.boxes);
    // The lower end of each feature that has a threshold, in the order of the features; the upper
    // end is the one after it.
    let mut sides: Vec<(usize, usize)> =
        known.frame.0.iter().enumerate().map(|(place, &(f, _))| (f, 2 * place)).collect();
    sides.sort_unstable();
    let mut questions = 0;
    for found in outcome.maximal.iter_mut().filter(|found| found.certified.is_none()) {
        let (lo, hi) = (&found.cells.lo, &found.cells.hi);
        let ends: Vec<u16> = known.frame.ends(lo, hi).collect();
        // A counterexample that the oracle returns here lies in one extension of the box and in no
        // other: it is of use for the boxes that follow.
        let met = boxes.extensions(&ends);
        let met = met.ok_or("a counterexample lies in a box of the history")?;
        let mut maximal = true;
        'extensions: for &(f, lower) in &sides {
            let below = (lo[f] > 0).then(|| (lower, lo[f] - 1));
            let above = (hi[f] < model.thresholds[f]).then(|| (lower + 1, hi[f] + 1));
            for (end, cell) in below.into_iter().chain(above) {
                questions += 1;
                if met[end] {
                    continue;
                }
                let mut added = found.cells.clone();
                (added.lo[f], added.hi[f]) = (cell, cell);
                match oracle.ask(model, &added) {
                    None => {
                        maximal = false;
                        break 'extensions;
                    }
                    Some(leaves) if model.is_counterexample_in(&leaves, &added) => {
                        boxes.push(&known.ends(model, &leaves));
                    }
                    Some(_) => {
                        return Err(
                            "the oracle returned leaves that are not a counterexample in the box"
                                .to_string(),
                        )
                    }
                }
            }
        }
        found.exact = Some(maximal);
    }
    outcome.exact_questions = Some(questions);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{is_mark, seed, Draws};

    #[test]
    fn the_seed_is_the_hash_fnv_1a() {
        assert_eq!(seed(""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(seed("a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(seed("foobar"), 0x8594_4171_f739_67e8);
    }

    #[test]
    fn the_draws_are_those_of_splitmix64() {
        let mut draws = Draws(0);
        assert_eq!(draws.next(), 0xe220_a839_7b1d_cdaf);
        assert_eq!(draws.next(), 0x6e78_9e6a_a1b9_65f4);
        assert_eq!(draws.next(), 0x06c4_5d18_8009_454f);
    }

    #[test]
    fn the_marks_of_the_progress() {
        let marks: Vec<usize> = (1..=1000).filter(|&n| is_mark(n)).collect();
        assert_eq!(marks, [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]);
    }
}
