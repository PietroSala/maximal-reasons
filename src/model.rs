//! The input of a run (`docs/SPEC.md`, section 1), and what is read off the trees once: for
//! every leaf that some point reaches, its box and the tests that lead to it.
//!
//! Everything is computed on cells. The cell `k` of a feature is the interval between its
//! thresholds number `k` and `k + 1`, the thresholds being numbered from 1; a point goes left at
//! the test on the threshold number `q` if its cell is below `q`.

use std::cmp::Ordering;
use std::sync::atomic::{self, AtomicU64};

use crate::bits::Bits;
use crate::json::Json;

/// The number of the models read so far by this process.
static MODELS: AtomicU64 = AtomicU64::new(0);

/// The bound on the integers of an instance: the largest absolute value of a leaf of each tree,
/// added over the trees, must be below it. A run adds one leaf for each tree, takes the difference
/// of two such sums, and changes it tree by tree: all of it then fits in 128 bits, with room to
/// spare.
const WIDE: u128 = 1 << 120;

/// Below this bound the same sums fit in 64 bits.
const NARROW: u128 = 1 << 56;

/// The most leaves of a tree that points reach: the searches of the oracle keep the leaves that a
/// box reaches in a tree as the bits of one word of 32 bits (`search.rs`).
pub const MOST_LEAVES: usize = 32;

/// The most features, and the most thresholds of one: what the searches keep holds a cell, twice
/// a cell and the ends of a box in 16 bits (`learnt.rs`).
const MOST_CELLS: usize = 32_767;

/// A decimal number as it is written: digits, with a point and a minus sign if needed. It is
/// compared exactly, digit by digit: no floating-point number enters the program.
struct Decimal<'a> {
    negative: bool,
    /// The digits before the point without the zeros at their beginning, and those after the
    /// point without the zeros at their end.
    whole: &'a str,
    part: &'a str,
}

impl<'a> Decimal<'a> {
    /// `None` if the text is not a decimal number: `12`, `-0.5` and `3.250` are, and `1e3`,
    /// `.5`, `5.` and `+1` are not.
    fn read(text: &'a str) -> Option<Decimal<'a>> {
        let digits = text.strip_prefix('-').unwrap_or(text);
        let (whole, part) = match digits.split_once('.') {
            Some((_, "")) => return None,
            Some(split) => split,
            None => (digits, ""),
        };
        let is_digits = |s: &str| s.bytes().all(|byte| byte.is_ascii_digit());
        if whole.is_empty() || !is_digits(whole) || !is_digits(part) {
            return None;
        }
        let (whole, part) = (whole.trim_start_matches('0'), part.trim_end_matches('0'));
        // zero has no sign
        let negative = text.starts_with('-') && !(whole.is_empty() && part.is_empty());
        Some(Decimal { negative, whole, part })
    }

    fn compare(&self, other: &Decimal) -> Ordering {
        // Without the signs: more digits before the point is more; with as many, the digits
        // decide, in their order, before the point and then after it.
        let size = |a: &Decimal, b: &Decimal| {
            a.whole.len().cmp(&b.whole.len()).then(a.whole.cmp(b.whole)).then(a.part.cmp(b.part))
        };
        match (self.negative, other.negative) {
            (false, false) => size(self, other),
            (true, true) => size(other, self),
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
        }
    }
}

/// A box: an interval of cells `[lo, hi]` for each feature.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct CellBox {
    pub lo: Vec<usize>,
    pub hi: Vec<usize>,
}

impl CellBox {
    /// Every point of `self` is in `other`.
    pub fn lies_in(&self, other: &CellBox) -> bool {
        (0..self.lo.len()).all(|f| other.lo[f] <= self.lo[f] && self.hi[f] <= other.hi[f])
    }

    /// The two boxes have a point in common.
    pub fn meets(&self, other: &CellBox) -> bool {
        (0..self.lo.len()).all(|f| self.lo[f].max(other.lo[f]) <= self.hi[f].min(other.hi[f]))
    }

    /// The number of the thresholds that the box crosses.
    pub fn crossings(&self) -> usize {
        (0..self.lo.len()).map(|f| self.hi[f] - self.lo[f]).sum()
    }
}

#[derive(Clone)]
pub enum Node {
    /// The test on the threshold number `q` of `feature`.
    Test { feature: usize, q: usize, left: usize, right: usize },
    /// A leaf, with an integer for each class.
    Leaf { values: Vec<i128> },
}

/// A leaf that some point reaches.
pub struct Leaf {
    pub tree: usize,
    pub node: usize,
    pub values: Vec<i128>,
    /// The box of the leaf: the points that reach it.
    pub cells: CellBox,
    /// The tests from the root to the leaf: the node, and whether the leaf is on its left.
    pub path: Vec<(usize, bool)>,
}

/// The largest absolute value of a leaf of each tree, added over the trees; `None` if it does not
/// fit in 128 bits.
fn reach(trees: &[Vec<Node>]) -> Option<u128> {
    trees.iter().try_fold(0u128, |reach, nodes| {
        let values = nodes.iter().filter_map(|node| match node {
            Node::Leaf { values } => values.iter().map(|value| value.unsigned_abs()).max(),
            Node::Test { .. } => None,
        });
        reach.checked_add(values.max().unwrap_or(0))
    })
}

pub struct Model {
    pub id: String,
    /// A number that no other model of this process has: what is computed once for a model and
    /// kept outside it, as the searches of the oracle, is kept under this number.
    pub serial: u64,
    /// The number of the thresholds of each feature.
    pub thresholds: Vec<usize>,
    pub trees: Vec<Vec<Node>>,
    /// The leaves that some point reaches, tree after tree. A leaf that no point reaches is in
    /// no profile and in no counterexample.
    pub leaves: Vec<Leaf>,
    /// The cells of the sample.
    pub sample: Vec<usize>,
    /// The class of the sample.
    pub class: usize,
    /// Whether the sums of the integers of the leaves fit in 64 bits (see `NARROW`), as they do
    /// under the hard vote: the oracle by branch and bound then computes in 64 bits.
    pub narrow: bool,
    classes: usize,
    /// For each tree and node, the place of the leaf in `leaves`.
    leaf_at: Vec<Vec<Option<usize>>>,
    /// The place in `leaves` of the first leaf of each tree and, at the end, their number.
    first_leaf: Vec<usize>,
    /// For each feature and each cell `k`: the leaves whose box has a cell from `k` on, and
    /// the leaves whose box has a cell up to `k`. The box of a leaf meets the interval of cells
    /// `[lo, hi]` if it has a cell from `lo` on and a cell up to `hi`.
    from: Vec<Vec<Bits>>,
    up_to: Vec<Vec<Bits>>,
    /// The place, among all the thresholds, of the first threshold of each feature.
    first_threshold: Vec<usize>,
    /// For each leaf: the classes to which it gives something, with their integers; and the
    /// features on which its box is not whole, with its first and its last cell.
    gives: Lists<(usize, i128)>,
    cuts: Lists<(usize, usize, usize)>,
}

/// Some lists, one after the other in one block of memory.
struct Lists<T> {
    from: Vec<usize>,
    items: Vec<T>,
}

impl<T> Lists<T> {
    fn new(lists: impl Iterator<Item = Vec<T>>) -> Lists<T> {
        let mut new = Lists { from: vec![0], items: Vec::new() };
        for list in lists {
            new.items.extend(list);
            new.from.push(new.items.len());
        }
        new
    }

    fn of(&self, at: usize) -> &[T] {
        &self.items[self.from[at]..self.from[at + 1]]
    }
}

impl Model {
    /// Reads one instance, a JSON object on one line.
    pub fn parse(line: &str) -> Result<Model, String> {
        let json = Json::parse(line)?;
        let id = json.field("id")?.string()?.to_string();
        Model::read(&id, &json).map_err(|e| format!("instance {id}: {e}"))
    }

    fn read(id: &str, json: &Json) -> Result<Model, String> {
        // The values of the thresholds are kept as text: the program computes on cells. It reads
        // them only to see that those of a feature are decimal numbers in strictly increasing
        // order: between two equal thresholds there would be a cell that holds no input.
        let mut thresholds = Vec::new();
        for values in json.field("thresholds")?.array()? {
            let mut below: Option<Decimal> = None;
            for value in values.array()? {
                let value = Decimal::read(value.string()?)
                    .ok_or_else(|| "a threshold that is not a decimal number".to_string())?;
                if below.is_some_and(|below| below.compare(&value) != Ordering::Less) {
                    return Err("thresholds that are not in strictly increasing order".to_string());
                }
                below = Some(value);
            }
            thresholds.push(values.array()?.len());
        }
        let features = thresholds.len();
        if features > MOST_CELLS || thresholds.iter().any(|&count| count > MOST_CELLS) {
            return Err(format!("more than {MOST_CELLS} features, or thresholds of one feature"));
        }
        let mut trees = Vec::new();
        let mut classes = None;
        let mut used: Vec<Vec<bool>> = thresholds.iter().map(|&n| vec![false; n]).collect();
        for tree in json.field("trees")?.array()? {
            let mut nodes = Vec::new();
            let count = tree.array()?.len();
            for node in tree.array()? {
                if node.has("v") {
                    let values = node.field("v")?.array()?;
                    let values: Vec<i128> =
                        values.iter().map(Json::wide).collect::<Result<_, _>>()?;
                    if *classes.get_or_insert(values.len()) != values.len() || values.is_empty() {
                        return Err("the leaves do not have one integer for each class".to_string());
                    }
                    nodes.push(Node::Leaf { values });
                } else {
                    let feature = node.field("f")?.index()?;
                    let q = node.field("q")?.index()?;
                    let left = node.field("l")?.index()?;
                    let right = node.field("r")?.index()?;
                    if feature >= features || q < 1 || q > thresholds[feature] {
                        return Err(format!(
                            "a test on the threshold {q} of the feature {feature}"
                        ));
                    }
                    if left >= count || right >= count {
                        return Err("a child that is not a node of the tree".to_string());
                    }
                    used[feature][q - 1] = true;
                    nodes.push(Node::Test { feature, q, left, right });
                }
            }
            trees.push(nodes);
        }
        if used.iter().flatten().any(|u| !u) {
            return Err("a threshold that no test uses".to_string());
        }
        let sample: Vec<usize> =
            json.field("cells")?.array()?.iter().map(Json::index).collect::<Result<_, _>>()?;
        if sample.len() != features || (0..features).any(|f| sample[f] > thresholds[f]) {
            return Err("the cells of the sample are not cells of the features".to_string());
        }
        // The integers of the leaves are read whole, in 128 bits, and what a run adds of them
        // must fit: an instance whose sums could leave the range is refused here, so that no
        // sum is ever cut.
        if reach(&trees).is_none_or(|reach| reach >= WIDE) {
            return Err("the integers of the leaves are too large: over one leaf for each tree \
                        their absolute values can add up to 2^120 or more"
                .to_string());
        }
        let model = Model::of(id, thresholds, trees, sample, classes.unwrap_or(1))?;
        for tree in 0..model.trees.len() {
            let count = model.leaves_of(tree).len();
            if count > MOST_LEAVES {
                return Err(format!(
                    "the tree {tree} has {count} leaves that points reach, more than {MOST_LEAVES}"
                ));
            }
        }
        Ok(model)
    }

    /// The model of `class` against the class of the sample: these two classes alone, in their
    /// order, the first with its advantage over the second, which has zero in every leaf. A tree
    /// whose leaves all give the same advantage gives it to every point: one leaf, at the end,
    /// stands for all these trees.
    pub fn against(&self, class: usize) -> Model {
        let pair =
            |advantage| if class < self.class { vec![advantage, 0] } else { vec![0, advantage] };
        let advantage = |values: &[i128]| values[class] - values[self.class];
        let mut rest = 0;
        let mut trees: Vec<Vec<Node>> = Vec::new();
        for (tree, nodes) in self.trees.iter().enumerate() {
            let mut of_leaves =
                self.leaves_of(tree).map(|leaf| advantage(&self.leaves[leaf].values));
            let first = of_leaves.next().expect("a tree has a leaf that a point reaches");
            if of_leaves.all(|other| other == first) {
                rest += first;
                continue;
            }
            let node = |node: &Node| match node {
                Node::Leaf { values } => Node::Leaf { values: pair(advantage(values)) },
                test => test.clone(),
            };
            trees.push(nodes.iter().map(node).collect());
        }
        trees.push(vec![Node::Leaf { values: pair(rest) }]);
        let model = Model::of(&self.id, self.thresholds.clone(), trees, self.sample.clone(), 2);
        model.expect("a part of a model that was read")
    }

    /// The model of these trees.
    fn of(
        id: &str,
        thresholds: Vec<usize>,
        trees: Vec<Vec<Node>>,
        sample: Vec<usize>,
        classes: usize,
    ) -> Result<Model, String> {
        let free = CellBox { lo: vec![0; thresholds.len()], hi: thresholds.clone() };

        // Going down from the root of each tree: the box of the points that arrive at a node,
        // and the tests on the way. A leaf at which no point arrives is left out.
        let mut leaves: Vec<Leaf> = Vec::new();
        let mut leaf_at = Vec::new();
        let mut first_leaf = vec![0];
        for (t, nodes) in trees.iter().enumerate() {
            if nodes.is_empty() {
                return Err(format!("the tree {t} has no node"));
            }
            let first = leaves.len();
            let mut visited = vec![false; nodes.len()];
            let mut todo = vec![(0, Some(free.clone()), Vec::new())];
            while let Some((at, cells, path)) = todo.pop() {
                if std::mem::replace(&mut visited[at], true) {
                    return Err(format!("the tree {t} is not a tree at its node {at}"));
                }
                match &nodes[at] {
                    &Node::Test { feature: f, q, left, right } => {
                        for (child, is_left) in [(left, true), (right, false)] {
                            // on the left the cells below q, on the right the cells from q
                            let below = cells.clone().and_then(|mut b| {
                                if is_left {
                                    b.hi[f] = b.hi[f].min(q - 1);
                                } else {
                                    b.lo[f] = b.lo[f].max(q);
                                }
                                (b.lo[f] <= b.hi[f]).then_some(b)
                            });
                            let mut tests = path.clone();
                            tests.push((at, is_left));
                            todo.push((child, below, tests));
                        }
                    }
                    Node::Leaf { values } => {
                        if let Some(cells) = cells {
                            leaves.push(Leaf {
                                tree: t,
                                node: at,
                                values: values.clone(),
                                cells,
                                path,
                            });
                        }
                    }
                }
            }
            if visited.contains(&false) {
                return Err(format!("the tree {t} has a node that is not below its root"));
            }
            leaves[first..].sort_by_key(|leaf| leaf.node);
            let mut places = vec![None; nodes.len()];
            for (place, leaf) in leaves.iter().enumerate().skip(first) {
                places[leaf.node] = Some(place);
            }
            leaf_at.push(places);
            first_leaf.push(leaves.len());
        }

        let mut from = Vec::new();
        let mut up_to = Vec::new();
        for (f, &last) in thresholds.iter().enumerate() {
            let cells = |has: &dyn Fn(&Leaf, usize) -> bool| -> Vec<Bits> {
                (0..=last)
                    .map(|k| {
                        let mut set = Bits::new(leaves.len());
                        for (place, leaf) in leaves.iter().enumerate() {
                            if has(leaf, k) {
                                set.insert(place);
                            }
                        }
                        set
                    })
                    .collect()
            };
            from.push(cells(&|leaf, k| leaf.cells.hi[f] >= k));
            up_to.push(cells(&|leaf, k| leaf.cells.lo[f] <= k));
        }

        let mut first_threshold = Vec::new();
        let mut total = 0;
        for &n in &thresholds {
            first_threshold.push(total);
            total += n;
        }
        let gives = Lists::new(leaves.iter().map(|leaf| {
            leaf.values.iter().copied().enumerate().filter(|&(_, value)| value != 0).collect()
        }));
        let cuts = Lists::new(leaves.iter().map(|leaf| {
            (0..thresholds.len())
                .map(|f| (f, leaf.cells.lo[f], leaf.cells.hi[f]))
                .filter(|&(f, lo, hi)| (lo, hi) != (0, thresholds[f]))
                .collect()
        }));
        let mut model = Model {
            gives,
            cuts,
            id: id.to_string(),
            narrow: reach(&trees).is_some_and(|reach| reach < NARROW),
            serial: MODELS.fetch_add(1, atomic::Ordering::Relaxed),
            thresholds,
            trees,
            leaves,
            sample,
            class: 0,
            classes,
            leaf_at,
            first_leaf,
            from,
            up_to,
            first_threshold,
        };
        model.class = model.vote(&model.reach(&model.sample));
        Ok(model)
    }

    /// The number `M` of the thresholds.
    pub fn threshold_count(&self) -> usize {
        self.thresholds.iter().sum()
    }

    /// The number of the classes.
    pub fn class_count(&self) -> usize {
        self.classes
    }

    /// The box of the cells of the sample.
    pub fn sample_box(&self) -> CellBox {
        CellBox { lo: self.sample.clone(), hi: self.sample.clone() }
    }

    /// The free box: every cell of every feature.
    pub fn free_box(&self) -> CellBox {
        CellBox { lo: vec![0; self.thresholds.len()], hi: self.thresholds.clone() }
    }

    /// The leaves that a cell vector reaches, one for each tree.
    pub fn reach(&self, cells: &[usize]) -> Vec<usize> {
        let mut leaves = Vec::with_capacity(self.trees.len());
        for (t, nodes) in self.trees.iter().enumerate() {
            let mut at = 0;
            while let Node::Test { feature, q, left, right } = nodes[at] {
                at = if cells[feature] < q { left } else { right };
            }
            leaves.push(self.leaf_at[t][at].expect("a leaf reached by a point"));
        }
        leaves
    }

    /// The vote on one leaf for each tree: the least class with the greatest sum.
    pub fn vote(&self, leaves: &[usize]) -> usize {
        let mut score = vec![0i128; self.classes];
        for &leaf in leaves {
            for &(c, value) in self.gives.of(leaf) {
                score[c] += value;
            }
        }
        let mut best = 0;
        for c in 1..self.classes {
            if score[c] > score[best] {
                best = c;
            }
        }
        best
    }

    /// The places in `leaves` of the leaves of a tree.
    pub fn leaves_of(&self, tree: usize) -> std::ops::Range<usize> {
        self.first_leaf[tree]..self.first_leaf[tree + 1]
    }

    /// Keeps, of a set of leaves, those whose box meets the interval of cells `[lo, hi]` of the
    /// feature `f`.
    pub fn keep_meeting(&self, leaves: &mut Bits, f: usize, lo: usize, hi: usize) {
        leaves.keep(&self.from[f][lo]);
        leaves.keep(&self.up_to[f][hi]);
    }

    /// The profile of a box: the leaves that its points reach, in all the trees. They are the
    /// leaves whose box meets the box on every feature.
    pub fn profile(&self, b: &CellBox) -> Bits {
        let mut profile = Bits::full(self.leaves.len());
        for f in 0..self.thresholds.len() {
            self.keep_meeting(&mut profile, f, b.lo[f], b.hi[f]);
        }
        profile
    }

    /// The thresholds that a box crosses. For the boxes around the sample, inclusion of boxes is
    /// inclusion of these sets.
    pub fn crossed(&self, b: &CellBox) -> Bits {
        let mut crossed = Bits::new(self.threshold_count());
        for f in 0..self.thresholds.len() {
            for q in b.lo[f] + 1..=b.hi[f] {
                crossed.insert(self.first_threshold[f] + q - 1);
            }
        }
        crossed
    }

    /// Intersects a box with those of some leaves. If they have no point in common, the box has on
    /// some feature a first cell after its last.
    pub fn meet(&self, leaves: &[usize], b: &mut CellBox) {
        for &leaf in leaves {
            for &(f, lo, hi) in self.cuts.of(leaf) {
                b.lo[f] = b.lo[f].max(lo);
                b.hi[f] = b.hi[f].min(hi);
            }
        }
    }

    /// Whether `leaves` is a counterexample of one leaf for each tree that lies in the box `b`:
    /// some point of `b` reaches them all, and their vote is not the class of the sample.
    pub fn is_counterexample_in(&self, leaves: &[usize], b: &CellBox) -> bool {
        let one_for_each_tree = leaves.len() == self.trees.len()
            && leaves
                .iter()
                .enumerate()
                .all(|(t, &l)| l < self.leaves.len() && self.leaves[l].tree == t);
        if !one_for_each_tree {
            return false;
        }
        // Boxes that meet two by two have a point in common: it is enough to intersect them.
        let mut common = b.clone();
        self.meet(leaves, &mut common);
        common.lo.iter().zip(&common.hi).all(|(lo, hi)| lo <= hi) && self.vote(leaves) != self.class
    }
}

#[cfg(test)]
mod tests {
    use std::cmp::Ordering;

    use super::{CellBox, Decimal, Model};

    fn boxed(lo: &[usize], hi: &[usize]) -> CellBox {
        CellBox { lo: lo.to_vec(), hi: hi.to_vec() }
    }

    /// The running example of the paper, with the sample z0: three trees over two features, the
    /// thresholds 2.5 and 4 of the first and 1 and 2 of the second; the soft vote, in tenths.
    const RUNNING: &str = r#"{"id":"running-example-z0","thresholds":[["2.5","4"],["1","2"]],
        "trees":[[{"f":0,"q":1,"l":1,"r":2},{"v":[9,1]},{"f":1,"q":1,"l":3,"r":4},{"v":[2,8]},{"v":[7,3]}],
                 [{"f":1,"q":2,"l":1,"r":4},{"f":0,"q":2,"l":2,"r":3},{"v":[8,2]},{"v":[3,7]},{"v":[1,9]}],
                 [{"f":0,"q":2,"l":1,"r":4},{"f":1,"q":1,"l":2,"r":3},{"v":[4,6]},{"v":[6,4]},{"v":[2,8]}]],
        "cells":[0,1]}"#;

    #[test]
    fn the_classes_of_the_running_example() {
        let model = Model::parse(RUNNING).unwrap();
        assert_eq!(model.threshold_count(), 4);
        assert_eq!(model.leaves.len(), 9);
        assert_eq!(model.class, 0);
        // The nine cell vectors, the second feature fastest: A at (0,0), (0,1), (0,2) and (1,1).
        let mut classes = Vec::new();
        for x1 in 0..3 {
            for x2 in 0..3 {
                classes.push(model.vote(&model.reach(&[x1, x2])));
            }
        }
        assert_eq!(classes, [0, 0, 0, 1, 0, 1, 1, 1, 1]);
    }

    #[test]
    fn the_boxes_and_the_profiles_of_the_running_example() {
        let model = Model::parse(RUNNING).unwrap();
        // The leaf a2 of the first tree: x1 > 2.5 and x2 <= 1.
        let a2 = &model.leaves[1];
        assert_eq!((a2.tree, a2.node), (0, 3));
        assert_eq!(a2.cells, boxed(&[1, 0], &[2, 0]));
        assert_eq!(a2.path, [(0, false), (2, true)]);
        // The profile of the box of the sample is {a1, b1, c2}.
        let profile = model.profile(&model.sample_box());
        let names: Vec<(usize, usize)> = (0..9)
            .filter(|&i| profile.contains(i))
            .map(|i| (model.leaves[i].tree, model.leaves[i].node))
            .collect();
        assert_eq!(names, [(0, 1), (1, 2), (2, 3)]);
        // R2 crosses the threshold 2.5 of the first feature only.
        let crossed = model.crossed(&boxed(&[0, 1], &[1, 1]));
        assert_eq!((0..4).filter(|&i| crossed.contains(i)).collect::<Vec<_>>(), [0]);
    }

    #[test]
    fn the_profile_of_every_box_of_the_running_example() {
        // The profile holds the leaves whose box meets the box: on all the 36 boxes.
        let model = Model::parse(RUNNING).unwrap();
        assert_eq!(
            (model.leaves_of(0), model.leaves_of(1), model.leaves_of(2)),
            (0..3, 3..6, 6..9)
        );
        let intervals = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];
        for x1 in intervals {
            for x2 in intervals {
                let b = boxed(&[x1.0, x2.0], &[x1.1, x2.1]);
                let profile = model.profile(&b);
                for (place, leaf) in model.leaves.iter().enumerate() {
                    assert_eq!(profile.contains(place), leaf.cells.meets(&b));
                }
            }
        }
    }

    #[test]
    fn the_model_of_a_class_against_that_of_the_sample() {
        // Four classes, three trees over one feature. The leaves of the second tree do not tell
        // the first three classes apart, and those of the last one the first two. On every cell
        // the two sums of the small model differ as those of the two classes in the whole model.
        let text = r#"{"id":"four","thresholds":[["1","2","3"]],"trees":[
            [{"f":0,"q":2,"l":1,"r":4},{"f":0,"q":1,"l":2,"r":3},{"v":[1,5,0,2]},{"v":[4,1,0,0]},{"v":[0,2,7,0]}],
            [{"f":0,"q":3,"l":1,"r":2},{"v":[2,3,3,0]},{"v":[0,1,1,9]}],
            [{"f":0,"q":2,"l":1,"r":2},{"v":[1,1,0,3]},{"v":[6,6,1,0]}]],"cells":[CELL]}"#;
        let mut trees = Vec::new();
        for cell in 0..4 {
            let model = Model::parse(&text.replace("CELL", &cell.to_string())).unwrap();
            for class in (0..4).filter(|&class| class != model.class) {
                let small = model.against(class);
                let (first, second) = (class.min(model.class), class.max(model.class));
                assert_eq!(
                    (small.class_count(), small.class),
                    (2, usize::from(class < model.class))
                );
                for x in 0..4 {
                    let sum = |model: &Model, c: usize| -> i128 {
                        model.reach(&[x]).iter().map(|&leaf| model.leaves[leaf].values[c]).sum()
                    };
                    assert_eq!(
                        sum(&small, 0) - sum(&small, 1),
                        sum(&model, first) - sum(&model, second),
                        "{cell} {class} {x}"
                    );
                }
                trees.push((first, second, small.trees.len()));
            }
        }
        trees.sort_unstable();
        trees.dedup();
        // The trees that tell the two classes apart, and one leaf for the others, if any.
        assert_eq!(trees, [(0, 1, 2), (0, 2, 3), (0, 3, 4), (1, 2, 3), (1, 3, 4)]);
    }

    #[test]
    fn a_leaf_that_no_point_reaches_is_left_out() {
        // x <= 1, then on the left x <= 2 again: its right leaf is reached by no point.
        let model = Model::parse(
            r#"{"id":"dead","thresholds":[["1","2"]],"trees":[[{"f":0,"q":1,"l":1,"r":4},
            {"f":0,"q":2,"l":2,"r":3},{"v":[1,0]},{"v":[0,1]},{"v":[0,1]}]],"cells":[0]}"#,
        )
        .unwrap();
        let nodes: Vec<usize> = model.leaves.iter().map(|l| l.node).collect();
        assert_eq!(nodes, [2, 4]);
        assert_eq!(model.leaves[0].cells, boxed(&[0], &[0]));
        assert_eq!(model.leaves[1].cells, boxed(&[1], &[2]));
    }

    #[test]
    fn ties_go_to_the_least_class() {
        // The two ensembles of the remark on the rule of ties: one feature, one threshold, one
        // tree. Both leaves carry (1/2, 1/2): every point has the first class.
        let even = r#"{"id":"e","thresholds":[["1"]],"trees":[[{"f":0,"q":1,"l":1,"r":2},{"v":[1,1]},{"v":[1,1]}]],"cells":[0]}"#;
        let model = Model::parse(even).unwrap();
        assert_eq!((model.vote(&model.reach(&[0])), model.vote(&model.reach(&[1]))), (0, 0));
        // The left leaf carries (0, 1) and the right one (1/2, 1/2): the classes are 2 and 1.
        let mixed = r#"{"id":"m","thresholds":[["1"]],"trees":[[{"f":0,"q":1,"l":1,"r":2},{"v":[0,2]},{"v":[1,1]}]],"cells":[0]}"#;
        let model = Model::parse(mixed).unwrap();
        assert_eq!((model.class, model.vote(&model.reach(&[1]))), (1, 0));
    }

    #[test]
    fn counterexamples_are_recognised() {
        let model = Model::parse(RUNNING).unwrap();
        let free = model.free_box();
        let leaves = model.reach(&[1, 2]); // a3, b3, c2: class B
        assert!(model.is_counterexample_in(&leaves, &free));
        assert!(!model.is_counterexample_in(&leaves, &model.sample_box()));
        // of the class A
        assert!(!model.is_counterexample_in(&model.reach(&[1, 1]), &free));
        // a2 asks x2 <= 1 and b3 asks x2 > 2: no point reaches both
        let apart = [1, model.reach(&[1, 2])[1], model.reach(&[2, 0])[2]];
        assert!(!model.is_counterexample_in(&apart, &free));
    }

    #[test]
    fn decimal_numbers_are_compared_exactly() {
        // In increasing order: each is less than those after it, equal to itself, and greater
        // than those before it.
        let increasing = [
            "-1000",
            "-12.5",
            "-12.25",
            "-12",
            "-3",
            "-0.5",
            "-0.25",
            "-0.0001",
            "0",
            "0.0001",
            "0.1",
            "0.10000000000000000001",
            "0.25",
            "0.5",
            "1",
            "1.5",
            "2",
            "9",
            "9.999",
            "10",
            "12",
            "12.25",
            "12.5",
            "100",
            "123456789012345678901234567890.1",
            "123456789012345678901234567890.10000000000000000000000001",
        ];
        for (i, a) in increasing.iter().enumerate() {
            for (j, b) in increasing.iter().enumerate() {
                let (a, b) = (Decimal::read(a).unwrap(), Decimal::read(b).unwrap());
                assert_eq!(a.compare(&b), i.cmp(&j), "{i} {j}");
            }
        }
        // The same number written in several ways.
        for same in [["0", "-0", "0.0", "000", "-0.000"], ["1.5", "1.50", "01.5", "001.500", "1.5"]]
        {
            for a in same {
                for b in same {
                    let (a, b) = (Decimal::read(a).unwrap(), Decimal::read(b).unwrap());
                    assert_eq!(a.compare(&b), Ordering::Equal);
                }
            }
        }
        let not_numbers = [
            "", "-", ".", ".5", "5.", "+1", "1e3", "1,5", "0x10", " 1", "1 ", "--1", "1.2.3", "NaN",
        ];
        for text in not_numbers {
            assert!(Decimal::read(text).is_none(), "{text:?}");
        }
    }

    #[test]
    fn refuses_thresholds_that_are_not_increasing() {
        // One feature with two thresholds, given as the text of the two.
        let with = |first: &str, second: &str| {
            let text = format!(
                r#"{{"id":"t","thresholds":[["{first}","{second}"]],"trees":[[{{"f":0,"q":1,"l":1,"r":2}},{{"v":[1,0]}},{{"f":0,"q":2,"l":3,"r":4}},{{"v":[0,1]}},{{"v":[1,0]}}]],"cells":[0]}}"#
            );
            Model::parse(&text).err()
        };
        for increasing in [("1", "2"), ("-0.5", "0.25"), ("0.3", "0.30000000000000004")] {
            assert!(with(increasing.0, increasing.1).is_none(), "{increasing:?}");
        }
        // Two equal thresholds: the cell between them would hold no input.
        for equal in [("1", "1"), ("1.5", "1.50"), ("0", "-0")] {
            let error = with(equal.0, equal.1).unwrap();
            assert!(error.contains("strictly increasing"), "{equal:?}: {error}");
        }
        for decreasing in [("2", "1"), ("10", "9"), ("-1", "-2"), ("0.25", "0.125")] {
            let error = with(decreasing.0, decreasing.1).unwrap();
            assert!(error.contains("strictly increasing"), "{decreasing:?}: {error}");
        }
        for not_numbers in [("a", "b"), ("1", "1e3"), ("", "1")] {
            let error = with(not_numbers.0, not_numbers.1).unwrap();
            assert!(error.contains("not a decimal number"), "{not_numbers:?}: {error}");
        }
    }

    #[test]
    fn the_integers_of_the_leaves_are_read_whole_or_refused() {
        // One feature with one threshold, and `trees` trees whose two leaves hold the two
        // integers given for the first class, and 0 for the second.
        let with = |trees: usize, left: &str, right: &str| {
            let tree =
                format!(r#"[{{"f":0,"q":1,"l":1,"r":2}},{{"v":[{left},0]}},{{"v":[{right},0]}}]"#);
            let all = vec![tree; trees].join(",");
            Model::parse(&format!(
                r#"{{"id":"w","thresholds":[["1"]],"trees":[{all}],"cells":[0]}}"#
            ))
        };
        // An integer of 75 bits is read whole, and the instance is not one of 64 bits.
        let model = with(100, "37778931862957161709567", "-37778931862957161709568").unwrap();
        assert_eq!(model.leaves[0].values, [(1i128 << 75) - 1, 0]);
        assert_eq!(model.leaves[1].values, [-(1i128 << 75), 0]);
        assert!(!model.narrow);
        assert_eq!(model.vote(&model.reach(&[0])), 0);
        assert_eq!(model.vote(&model.reach(&[1])), 1);
        // The sums fit in 64 bits when the largest values of the trees add up to less than
        // 2^56: with a hundred trees, up to 2^56 / 100.
        assert!(with(100, "720575940379279", "0").unwrap().narrow);
        assert!(!with(100, "720575940379280", "0").unwrap().narrow);
        assert!(with(1, "-72057594037927935", "7").unwrap().narrow);
        assert!(!with(1, "5", "-72057594037927936").unwrap().narrow);
        // Refused: the largest values of the trees add up to 2^120 or more.
        let limit = 1u128 << 120;
        assert!(with(1, &(limit - 1).to_string(), "0").is_ok());
        let error = with(1, &limit.to_string(), "0").err().unwrap();
        assert!(error.contains("too large"), "{error}");
        assert!(with(4, &(limit / 4 - 1).to_string(), "0").is_ok());
        assert!(with(4, &(limit / 4).to_string(), "0").err().unwrap().contains("too large"));
        assert!(with(4, "0", &format!("-{}", limit / 4)).err().unwrap().contains("too large"));
        // An integer beyond 128 bits is not an integer of an instance, and the message says so.
        let beyond = "170141183460469231731687303715884105728"; // 2^127
        assert!(with(1, beyond, "0").err().unwrap().contains("beyond 128 bits"));
        assert!(with(1, &format!("-{beyond}"), "0").err().unwrap().contains("too large"));
        assert!(with(1, &format!("-{beyond}9"), "0").err().unwrap().contains("beyond 128 bits"));
    }

    #[test]
    fn refuses_a_wrong_input() {
        let unused = r#"{"id":"u","thresholds":[["1","2"]],"trees":[[{"f":0,"q":1,"l":1,"r":2},{"v":[1]},{"v":[1]}]],"cells":[0]}"#;
        assert!(Model::parse(unused).err().unwrap().contains("no test uses"));
        let shared = r#"{"id":"s","thresholds":[["1"]],"trees":[[{"f":0,"q":1,"l":1,"r":1},{"v":[1]}]],"cells":[0]}"#;
        assert!(Model::parse(shared).err().unwrap().contains("not a tree"));
        let cell = r#"{"id":"c","thresholds":[["1"]],"trees":[[{"f":0,"q":1,"l":1,"r":2},{"v":[1]},{"v":[1]}]],"cells":[2]}"#;
        assert!(Model::parse(cell).err().unwrap().contains("cells of the sample"));
    }

    #[test]
    fn refuses_what_the_searches_cannot_hold() {
        // One feature, and one tree that tests its thresholds one after the other, the least first:
        // it has a leaf more than thresholds.
        let chain = |thresholds: usize, end: &str| {
            let mut nodes = Vec::new();
            for q in 1..=thresholds {
                nodes.push(format!(r#"{{"f":0,"q":{q},"l":{},"r":{}}}"#, 2 * q - 1, 2 * q));
                nodes.push(format!(r#"{{"v":[{},{}]}}"#, q % 2, (q + 1) % 2));
            }
            let values: Vec<String> = (1..=thresholds).map(|q| format!("\"{q}\"")).collect();
            format!(
                r#"{{"id":"chain","thresholds":[[{}]],"trees":[[{},{end}]],"cells":[0]}}"#,
                values.join(","),
                nodes.join(",")
            )
        };
        let leaf = r#"{"v":[1,0]}"#;
        assert_eq!(Model::parse(&chain(31, leaf)).unwrap().leaves.len(), 32);
        let error = Model::parse(&chain(32, leaf)).err().unwrap();
        assert!(error.contains("33 leaves that points reach, more than 32"), "{error}");
        // A leaf that no point reaches does not count: after the last threshold the first one again.
        let dead = r#"{"f":0,"q":1,"l":63,"r":64},{"v":[0,1]},{"v":[1,0]}"#;
        assert_eq!(Model::parse(&chain(31, dead)).unwrap().leaves.len(), 32);
        // The thresholds of a feature and the features are counted before the trees are read.
        let thresholds = |count: usize| {
            let values: Vec<String> = (1..=count).map(|q| format!("\"{q}\"")).collect();
            format!(r#"{{"id":"t","thresholds":[[{}]],"trees":[],"cells":[0]}}"#, values.join(","))
        };
        let features = |count: usize| {
            let (none, cells) = (vec!["[]"; count].join(","), vec!["0"; count].join(","));
            format!(r#"{{"id":"f","thresholds":[{none}],"trees":[],"cells":[{cells}]}}"#)
        };
        for text in [thresholds(32_768), features(32_768)] {
            let error = Model::parse(&text).err().unwrap();
            assert!(error.contains("more than 32767"), "{error}");
        }
        let error = Model::parse(&thresholds(32_767)).err().unwrap();
        assert!(error.contains("a threshold that no test uses"), "{error}");
        assert!(Model::parse(&features(32_767)).is_ok());
    }

    #[test]
    fn refuses_an_instance_whose_sums_leave_128_bits() {
        // The bound of an instance adds the largest absolute value of a leaf of each tree. With two
        // trees and more whose leaves hold -2^127, or one with -2^127 beside one with 2^127 - 1,
        // this sum does not fit in the unsigned 128 bits in which it is made: the instance is
        // refused with the message of the bound, as when the sum is 2^120.
        let tree = |value: i128| {
            format!(r#"[{{"f":0,"q":1,"l":1,"r":2}},{{"v":[{value},0]}},{{"v":[0,0]}}]"#)
        };
        let read = |values: &[i128]| {
            let trees: Vec<String> = values.iter().map(|&value| tree(value)).collect();
            Model::parse(&format!(
                r#"{{"id":"sums","thresholds":[["1"]],"trees":[{}],"cells":[0]}}"#,
                trees.join(",")
            ))
        };
        let (least, most) = (i128::MIN, i128::MAX);
        for values in [
            vec![least; 2],
            vec![least; 3],
            vec![least; 4],
            vec![least, most],
            vec![most; 2],
            vec![1 << 120],
            vec![1 << 119, -(1 << 119)],
        ] {
            let error = read(&values).err().unwrap();
            assert!(error.contains("too large"), "{values:?}: {error}");
        }
        assert!(!read(&[1 << 119, (1 << 119) - 1]).unwrap().narrow);
        assert!(!read(&[1 << 55, -(1 << 55)]).unwrap().narrow);
        assert!(read(&[1 << 55, 1 - (1 << 55)]).unwrap().narrow);
    }
}
