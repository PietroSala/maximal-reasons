//! The better bound that helps a long search of the oracle (`docs/SPEC.md`, section 5).
//!
//! The first bound of a box adds the largest advantage that each tree still reaches in it. It is
//! far from the truth when the best leaves of two trees ask for different cells of a feature.
//! Here each tree has a number for each cell of each feature that it tests, and the numbers of the
//! trees on one cell add up to zero: they are the numbers of the paper, called multipliers here. A
//! point adds to the advantage of the leaf that it reaches in a tree the multipliers of the tree on
//! its cells: over all the trees this adds nothing, but the largest value that each tree can give
//! changes. So, whatever the multipliers are, the largest values of the trees add up to a bound.
//!
//! The multipliers are made one feature at a time. Each tree says, for each cell of the feature,
//! how much it can still give to a point with this cell, and the multipliers bring all the trees
//! to the mean of what they say. No step makes the bound larger, but for the units lost in the
//! division, which are counted. A pass is a step on each feature, from the multipliers that the
//! last pass has left. A box has several, as long as they help.
//!
//! A tree has a part in a step only if its leaves that the box reaches are told apart by one of its
//! tests on the feature. On the other features it gives the same on every cell of the box, and with
//! no multipliers there the bound is no larger. A tree with few leaves left has few such tests.
//!
//! The computation is with integers, and its bound holds for all the numbers that a pass may
//! start from: that a box holds no solution rests on additions and comparisons, and on nothing
//! that was computed before.
//!
//! The values of the leaves after a pass say more than the bound. With them `narrow` takes away
//! from a box cells that no solution has, and `cuts` gives for each feature the threshold where the
//! box is to be cut in two. They serve the search by halves (`search/halves.rs`).

use std::cmp::Reverse;
use std::ops::Range;

use crate::model::{CellBox, Model, Node};

/// The advantages are brought to a scale where the largest absolute values of the trees add up to
/// less than two to this power.
const BITS: u32 = 32;

/// What a tree says to a step is not taken further from zero than this. With fewer than 2^24 pairs
/// of a tree and a feature that it tests, no sum then leaves the 64 bits: a multiplier is at most
/// 2^37 from zero, a part from which a pass starts at most 2^38, and the value of a leaf is its
/// advantage and one of these for each pair.
const FAR: i64 = 1 << 36;

/// A box has another pass as long as the last one has taken from the bound more than one part in
/// this many of what is still over the need of the class. What is over becomes smaller by more than
/// a third at each of these passes, so there are fewer than 110 from any number of 64 bits.
const RATE: i64 = 2;

/// A tree and a feature that it tests. The tests of the tree on the feature cut its cells into
/// pieces, and the box of a leaf has whole pieces.
struct Pair {
    feature: usize,
    /// The places of its pieces in `cuts` and in `piece`.
    pieces: Range<usize>,
    /// The place in `spans` and in `part` of the first leaf of its tree.
    first: usize,
    /// The place in `piece_of` of the first cell of the feature.
    cells: usize,
}

/// The multipliers of a class, for all the boxes.
pub struct Multipliers {
    /// The pairs, tree after tree, and those of each tree; and the first leaf of each tree.
    pairs: Vec<Pair>,
    of_tree: Vec<Range<usize>>,
    first_leaf: Vec<usize>,
    /// For each piece of a pair, its first cell, and the number that a step is working on; and for
    /// each cell of the feature of a pair, its piece.
    cuts: Vec<usize>,
    piece: Vec<i64>,
    piece_of: Vec<u16>,
    /// For each pair and each leaf of its tree, the first and the last piece of the box of the
    /// leaf, and the part of the feature in the value of the leaf: the largest multiplier of the
    /// tree on the cells of the leaf that were in the box of the last pass in which the pair took
    /// part.
    spans: Vec<(u16, u16)>,
    part: Vec<i64>,
    /// For each tree its tests: the leaves on the left and those on the right, as bits, by their
    /// number in the tree, and the pair of the feature, by its number among those of the tree.
    tests: Vec<Vec<(u64, u64, u32)>>,
    /// The passes made so far.
    pub passes: u64,
    /// To scale: the advantage of the class in each leaf, and the least sum of advantages with
    /// which it beats the class of the sample.
    advantage: Vec<i64>,
    least: i64,
    now: Now,
}

/// The box that is asked about: kept here for its memory.
#[derive(Default)]
struct Now {
    /// The box, and what `narrow` leaves of it.
    b: CellBox,
    left: CellBox,
    /// The leaves reached in the trees where they differ in advantage, tree after tree, by their
    /// number in the tree; their values; and the places of those of each tree.
    leaves: Vec<usize>,
    value: Vec<i64>,
    trees: Vec<Range<usize>>,
    /// For each feature, the pairs that take part in a pass. There is no step if there is only one.
    taking: Vec<Vec<Taking>>,
    /// For each cell of a feature in the box: the sum or the mean of what the trees can give, and
    /// its largest value up to the cell and from the cell on.
    mean: Vec<i64>,
    before: Vec<i64>,
    after: Vec<i64>,
}

/// A pair that takes part in a pass: its place in `pairs`, its tree by its place in `trees`, and the
/// first and the last of its pieces that meet the box.
#[derive(Clone, Copy)]
struct Taking {
    at: usize,
    tree: usize,
    first: usize,
    last: usize,
}

/// A cut of a box in two, between the cells `cell - 1` and `cell` of a feature. The cuts are in the
/// order in which they are tried: first those on a feature with multipliers, then those with a
/// smaller loss, then those on a feature with more trees.
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Cut {
    /// Whether only one tree takes part on the feature.
    alone: bool,
    /// The trees that take part on the feature can give, on some cell of the box, a largest sum. This
    /// is what they lose of it on one side of the cut, that where they lose more.
    loss: i64,
    trees: Reverse<usize>,
    pub feature: usize,
    pub cell: usize,
}

impl Multipliers {
    /// The multipliers of a class, all zero, from its advantage in each leaf and the least sum
    /// of advantages with which it beats the class of the sample.
    pub fn new(model: &Model, advantage: &[i128], least: i128) -> Multipliers {
        // The scale is a power of two. Small integers become larger, and nothing is lost; large
        // ones become smaller and are rounded up, so that a bound on their sum is a bound.
        let largest = |tree| model.leaves_of(tree).map(|leaf| advantage[leaf].unsigned_abs()).max();
        let sum: u128 = (0..model.trees.len()).filter_map(largest).sum();
        let bits = u128::BITS - sum.leading_zeros();
        let (up, down) = (BITS.saturating_sub(bits), bits.saturating_sub(BITS));
        let to_scale = |value: i128| -(-(value << up) >> down) as i64;

        let mut new = Multipliers {
            pairs: Vec::new(),
            of_tree: Vec::new(),
            piece_of: Vec::new(),
            tests: Vec::new(),
            first_leaf: (0..model.trees.len()).map(|tree| model.leaves_of(tree).start).collect(),
            cuts: Vec::new(),
            piece: Vec::new(),
            spans: Vec::new(),
            part: Vec::new(),
            passes: 0,
            advantage: advantage.iter().map(|&value| to_scale(value)).collect(),
            least: to_scale(least),
            now: Now { taking: vec![Vec::new(); model.thresholds.len()], ..Now::default() },
        };
        for tree in 0..model.trees.len() {
            let first_pair = new.pairs.len();
            let boxes = || model.leaves_of(tree).map(|leaf| &model.leaves[leaf].cells);
            for feature in 0..model.thresholds.len() {
                let mut cuts: Vec<usize> = boxes().map(|cells| cells.lo[feature]).collect();
                cuts.sort_unstable();
                cuts.dedup();
                if cuts.len() == 1 {
                    continue; // the tree does not test the feature
                }
                let pieces = new.cuts.len()..new.cuts.len() + cuts.len();
                let (first, cells) = (new.spans.len(), new.piece_of.len());
                new.pairs.push(Pair { feature, pieces, first, cells });
                let place = |cell| (cuts.partition_point(|&cut| cut <= cell) - 1) as u16;
                new.piece_of.extend((0..=model.thresholds[feature]).map(place));
                let span = |cells: &CellBox| (place(cells.lo[feature]), place(cells.hi[feature]));
                new.spans.extend(boxes().map(span));
                new.cuts.extend(&cuts);
            }
            new.of_tree.push(first_pair..new.pairs.len());
            assert!(model.leaves_of(tree).len() <= 64, "a tree with more than 64 leaves");
            let mut sides = vec![(0u64, 0u64); model.trees[tree].len()];
            for (number, leaf) in model.leaves_of(tree).enumerate() {
                for &(node, on_the_left) in &model.leaves[leaf].path {
                    let side = if on_the_left { &mut sides[node].0 } else { &mut sides[node].1 };
                    *side |= 1 << number;
                }
            }
            let test = |(node, &(left, right)): (usize, &(u64, u64))| match model.trees[tree][node]
            {
                Node::Test { feature, .. } if left != 0 && right != 0 => {
                    let of_feature =
                        new.pairs[first_pair..].iter().position(|pair| pair.feature == feature);
                    Some((left, right, of_feature.expect("a feature that the tree tests") as u32))
                }
                _ => None,
            };
            let tests = sides.iter().enumerate().filter_map(test).collect();
            new.tests.push(tests);
        }
        assert!(new.pairs.len() < 1 << 24, "too many pairs of a tree and a feature");
        new.part.resize(new.spans.len(), 0);
        new.piece.resize(new.cuts.len(), 0);
        new
    }

    /// The parts as they are now.
    pub fn kept(&self) -> Vec<i64> {
        self.part.clone()
    }

    /// Puts back parts that were kept: the next pass starts from them.
    pub fn start_from(&mut self, kept: &[i64]) {
        self.part.copy_from_slice(kept);
    }

    /// Whether the multipliers show that the box `b` holds no solution. `reached` gives the leaves
    /// that the box reaches in each of the `count` trees.
    pub fn cut(
        &mut self,
        b: &CellBox,
        count: usize,
        reached: impl Fn(usize, &mut Vec<usize>),
    ) -> bool {
        self.over(b, count, reached, RATE) < 0
    }

    /// The bound of the box `b` less the need of the class: below zero, the box holds no solution.
    /// The box has another pass as long as the last one has taken from the bound more than one part
    /// in `rate` of what is still over the need.
    pub fn over(
        &mut self,
        b: &CellBox,
        count: usize,
        reached: impl Fn(usize, &mut Vec<usize>),
        rate: i64,
    ) -> i64 {
        // The leaves reached in each tree, by their number in it, and their advantages; only where
        // these differ: the other trees give the same to every point. With them, for each
        // feature, the pairs of these trees that cut its cells in the box.
        let mut given_by_the_others = 0;
        let Now { b: now, leaves, value, trees, taking, .. } = &mut self.now;
        now.clone_from(b);
        leaves.clear();
        value.clear();
        trees.clear();
        taking.iter_mut().for_each(Vec::clear);
        for tree in 0..count {
            let start = leaves.len();
            reached(tree, leaves);
            for leaf in &mut leaves[start..] {
                value.push(self.advantage[*leaf]);
                *leaf -= self.first_leaf[tree];
            }
            if value[start..].iter().all(|&other| other == value[start]) {
                given_by_the_others += value[start];
                leaves.truncate(start);
                value.truncate(start);
                continue;
            }
            // Only the tests with leaves reached on both sides tell these leaves apart: on the other
            // features the tree gives the same on every cell of the box.
            let word = leaves[start..].iter().fold(0u64, |word, &leaf| word | 1 << leaf);
            let mut apart = 0u64;
            for &(left, right, pair) in &self.tests[tree] {
                apart |= u64::from(word & left != 0 && word & right != 0) << pair;
            }
            while apart != 0 {
                let at = self.of_tree[tree].start + apart.trailing_zeros() as usize;
                apart &= apart - 1;
                let Pair { feature: f, cells, .. } = self.pairs[at];
                let first = usize::from(self.piece_of[cells + b.lo[f]]);
                let last = usize::from(self.piece_of[cells + b.hi[f]]);
                taking[f].push(Taking { at, tree: trees.len(), first, last });
            }
            trees.push(start..leaves.len());
        }
        // A feature has multipliers if two of these trees or more cut its cells in the box. They
        // start from those of the last pass in which they took part, the parts of a pair moved by one
        // number so that the first is zero. This changes nothing in what a pass gives; without it
        // they move away from zero, from a box to the next and with no end, and with numbers near
        // `FAR` the bound is worth little.
        for list in taking.iter().filter(|list| list.len() > 1) {
            for &Taking { at, tree, .. } in list {
                let part = &mut self.part[self.pairs[at].first..];
                let of_tree = trees[tree].clone();
                let first = part[leaves[of_tree.start]];
                for i in of_tree {
                    part[leaves[i]] -= first;
                    value[i] += part[leaves[i]];
                }
            }
        }

        let need = self.least - given_by_the_others;
        let mut last = i64::MAX;
        loop {
            let bound = self.pass();
            self.passes += 1;
            if bound < need || last.saturating_sub(bound).saturating_mul(rate) <= bound - need {
                return bound - need;
            }
            last = bound;
        }
    }

    /// What each tree that takes part on a feature can give on each cell of the box, without its
    /// multipliers on this feature: for each piece, in `piece`; and in `mean` the steps of the sum of
    /// the trees, from a cell to the next. A number is not taken further from zero than `far`.
    fn give(&mut self, f: usize, far: i64) {
        let Now { b, leaves, value, trees, taking, mean, .. } = &mut self.now;
        let alone = taking[f].len() == 1;
        let lo = b.lo[f];
        mean.clear();
        mean.resize(b.hi[f] - lo + 1, 0);
        for &Taking { at, tree, first, last } in &taking[f] {
            let Pair { pieces, first: of_pair, .. } = &self.pairs[at];
            let piece = &mut self.piece[pieces.start + first..=pieces.start + last];
            let cuts = &self.cuts[pieces.start + first..=pieces.start + last];
            let (spans, part) = (&self.spans[*of_pair..], &self.part[*of_pair..]);
            piece.fill(-far);
            for i in trees[tree].clone() {
                let own = if alone { 0 } else { part[leaves[i]] };
                let given = (value[i] - own).clamp(-far, far);
                let (from, to) = spans[leaves[i]];
                let from = usize::from(from).max(first) - first;
                let to = usize::from(to).min(last) - first;
                for most in &mut piece[from..=to] {
                    *most = given.max(*most);
                }
            }
            mean[0] += piece[0];
            for k in 1..piece.len() {
                mean[cuts[k] - lo] += piece[k] - piece[k - 1];
            }
        }
    }

    /// A pass on the box: a step on each feature with multipliers. It returns the bound of the
    /// trees where the leaves differ.
    fn pass(&mut self) -> i64 {
        let mut bound = 0;
        for f in 0..self.now.taking.len() {
            if self.now.taking[f].len() < 2 {
                continue;
            }
            // The mean of what the trees can give, from the steps of their sum.
            self.give(f, FAR);
            let Now { b, leaves, value, trees, taking, mean, before, after, .. } = &mut self.now;
            let (lo, list) = (b.lo[f], &taking[f]);
            let count = list.len() as i64;
            let (mut sum, mut now) = (0, 0);
            for (cell, step) in mean.iter_mut().enumerate() {
                if cell == 0 || *step != 0 {
                    sum += *step;
                    now = sum.div_euclid(count);
                }
                *step = now;
            }
            bound += count - 1; // the most that the division has lost on a cell
            largest_so_far(mean, before, after);

            // The multiplier of a tree on a cell is the mean less what the tree can give.
            for &Taking { at, tree, first, last } in list {
                let Pair { pieces, first: of_pair, .. } = &self.pairs[at];
                let piece = &mut self.piece[pieces.start + first..=pieces.start + last];
                let cuts = &self.cuts[pieces.start + first..=pieces.start + last];
                let end = piece.len() - 1;
                piece[0] = before[cuts[1] - lo - 1] - piece[0];
                for k in 1..end {
                    let of_piece = mean[cuts[k] - lo..cuts[k + 1] - lo].iter().max();
                    piece[k] = of_piece.expect("a cell") - piece[k];
                }
                piece[end] = after[cuts[end] - lo] - piece[end];
                let (spans, part) = (&self.spans[*of_pair..], &mut self.part[*of_pair..]);
                for i in trees[tree].clone() {
                    let (from, to) = spans[leaves[i]];
                    let from = usize::from(from).max(first) - first;
                    let to = usize::from(to).min(last) - first;
                    let new = *piece[from..=to].iter().max().expect("a leaf that the box reaches");
                    value[i] += new - part[leaves[i]];
                    part[leaves[i]] = new;
                }
            }
        }
        bound + self.now.most().sum::<i64>()
    }

    /// What the trees that take part on a feature can give together on each cell of the box, without
    /// their multipliers on this feature: in `mean`. Here no number is brought nearer to zero, which
    /// could take away a solution.
    fn give_together(&mut self, f: usize) {
        self.give(f, i64::MAX);
        let mut sum = 0;
        for step in &mut self.now.mean {
            sum += *step;
            *step = sum;
        }
    }

    /// What is left of the box that has just had its passes, with a bound that is `over` the need of
    /// the class: at the ends of each feature the cells that no solution has are taken away. `None`
    /// if a feature has no cell left: the box holds no solution. With the box comes a point to be
    /// tried, with the cells on which the trees can give the most together.
    pub fn narrow(&mut self, over: i64) -> Option<(&CellBox, Vec<usize>)> {
        let (mut left, mut cells) = (self.now.b.clone(), self.now.b.lo.clone());
        let most: Vec<i64> = self.now.most().collect();
        for f in 0..self.now.taking.len() {
            if self.now.taking[f].is_empty() {
                continue;
            }
            self.give_together(f);
            let Now { b, taking, mean, .. } = &self.now;
            // The advantages of a solution with a cell add up to at most the bound, with what these
            // trees can give on the cell in the place of their largest values, and without the units
            // that the division has lost on the feature.
            let of_list: i64 = taking[f].iter().map(|taking| most[taking.tree]).sum();
            let least = of_list + taking[f].len() as i64 - 1 - over;
            left.lo[f] = b.lo[f] + mean.iter().position(|&given| given >= least)?;
            left.hi[f] = b.lo[f] + mean.iter().rposition(|&given| given >= least)?;
            let largest = mean.iter().max().expect("a cell");
            cells[f] += mean.iter().position(|given| given == largest).expect("the largest");
        }
        self.now.left = left;
        Some((&self.now.left, cells))
    }

    /// The cuts to be tried on what `narrow` has left of the box: on each feature where some tree
    /// takes part, the one with the smallest loss among the thresholds of these trees; if there are
    /// more, that in the middle.
    pub fn cuts(&mut self) -> Vec<Cut> {
        let mut all = Vec::new();
        for f in 0..self.now.taking.len() {
            if self.now.taking[f].is_empty() {
                continue;
            }
            self.give_together(f);
            let Now { b, left, taking, mean, before, after, .. } = &mut self.now;
            let (lo, hi) = (left.lo[f], left.hi[f]);
            largest_so_far(&mean[lo - b.lo[f]..=hi - b.lo[f]], before, after);
            let mut of_trees = Vec::new();
            for &Taking { at, first, last, .. } in &taking[f] {
                let start = self.pairs[at].pieces.start;
                let cuts = &self.cuts[start + first + 1..=start + last];
                let inside = cuts.iter().filter(|&&cell| lo < cell && cell <= hi);
                of_trees.extend(inside.map(|&cell| {
                    let worse = before[cell - lo - 1].min(after[cell - lo]);
                    (after[0] - worse, cell)
                }));
            }
            of_trees.sort_unstable();
            of_trees.dedup();
            let Some(&(loss, _)) = of_trees.first() else {
                continue;
            };
            let ties = of_trees.partition_point(|cut| cut.0 == loss);
            all.push(Cut {
                alone: taking[f].len() == 1,
                loss,
                trees: Reverse(taking[f].len()),
                feature: f,
                cell: of_trees[ties / 2].1,
            });
        }
        all.sort_unstable();
        all
    }
}

impl Now {
    /// The largest value of a leaf in each of the trees where the leaves differ.
    fn most(&self) -> impl Iterator<Item = i64> + '_ {
        self.trees.iter().map(|tree| *self.value[tree.clone()].iter().max().expect("a leaf"))
    }
}

/// For each place of a list, its largest number up to the place and from the place on.
fn largest_so_far(numbers: &[i64], before: &mut Vec<i64>, after: &mut Vec<i64>) {
    let mut most = i64::MIN;
    before.clear();
    before.extend(numbers.iter().map(|&number| {
        most = most.max(number);
        most
    }));
    most = i64::MIN;
    after.resize(numbers.len(), 0);
    for (after, &number) in after.iter_mut().zip(numbers).rev() {
        most = most.max(number);
        *after = most;
    }
}

#[cfg(test)]
pub mod tests {
    use std::cmp::Reverse;

    use super::{Cut, Multipliers, BITS, FAR, RATE};
    use crate::model::{CellBox, Model, Node};

    /// Numbers drawn one after the other, the same at each run: a number below `below`.
    pub struct Draws(pub u64);

    impl Draws {
        pub fn below(&mut self, below: usize) -> usize {
            self.0 = self.0.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
            ((self.0 >> 33) % below as u64) as usize
        }
    }

    /// Trees of depth at most three drawn at random, over features with `last` thresholds, with
    /// two classes. `value` draws the integer of a leaf. For each feature a tree with nothing in
    /// its leaves tests all the thresholds, as an instance must.
    pub fn drawn(
        draws: &mut Draws,
        features: usize,
        last: usize,
        trees: usize,
        value: fn(&mut Draws) -> i128,
    ) -> Model {
        Model::parse(&drawn_text(draws, features, last, trees, value)).unwrap()
    }

    fn drawn_text(
        draws: &mut Draws,
        features: usize,
        last: usize,
        trees: usize,
        value: fn(&mut Draws) -> i128,
    ) -> String {
        fn grow(
            draws: &mut Draws,
            size: (usize, usize),
            depth: usize,
            value: fn(&mut Draws) -> i128,
            nodes: &mut Vec<String>,
        ) {
            let at = nodes.len();
            nodes.push(String::new());
            if depth == 0 || draws.below(4) == 0 {
                nodes[at] = format!(r#"{{"v":[{},{}]}}"#, value(draws), value(draws));
                return;
            }
            let (f, q) = (draws.below(size.0), 1 + draws.below(size.1));
            grow(draws, size, depth - 1, value, nodes);
            let right = nodes.len();
            grow(draws, size, depth - 1, value, nodes);
            nodes[at] = format!(r#"{{"f":{f},"q":{q},"l":{},"r":{right}}}"#, at + 1);
        }
        let mut all: Vec<String> = Vec::new();
        for f in 0..features {
            let test =
                |q| format!(r#"{{"f":{f},"q":{q},"l":{},"r":{}}},{{"v":[0,0]}}"#, 2 * q - 1, 2 * q);
            let tests: Vec<String> = (1..=last).map(test).collect();
            all.push(format!(r#"[{},{{"v":[0,0]}}]"#, tests.join(",")));
        }
        for _ in 0..trees {
            let mut nodes = Vec::new();
            grow(draws, (features, last), 3, value, &mut nodes);
            all.push(format!("[{}]", nodes.join(",")));
        }
        let values: Vec<String> = (1..=last).map(|q| format!("\"{q}\"")).collect();
        let cells: Vec<String> = (0..features).map(|_| draws.below(last + 1).to_string()).collect();
        format!(
            r#"{{"id":"drawn","thresholds":[{}],"trees":[{}],"cells":[{}]}}"#,
            vec![format!("[{}]", values.join(",")); features].join(","),
            all.join(","),
            cells.join(",")
        )
    }

    /// Trees drawn at random, and one more with one leaf, which makes the vote as close as it can be:
    /// at the best point for the second class this just wins, or it has a tie, which it loses. So few
    /// points are solutions, or none, and the bounds say it late.
    pub fn drawn_close(
        draws: &mut Draws,
        features: usize,
        last: usize,
        trees: usize,
        value: fn(&mut Draws) -> i128,
    ) -> Model {
        let text = drawn_text(draws, features, last, trees, value);
        let model = Model::parse(&text).unwrap();
        let advantage = |cells: Vec<usize>| {
            let leaves = model.reach(&cells).into_iter().map(|leaf| &model.leaves[leaf].values);
            leaves.map(|values| values[1] - values[0]).sum::<i128>()
        };
        let largest = points(&model.free_box()).into_iter().map(advantage).max().unwrap();
        let against = largest - draws.below(2) as i128;
        let more = format!(r#",[{{"v":[{against},0]}}]],"cells":"#);
        Model::parse(&text.replace(r#"],"cells":"#, &more)).unwrap()
    }

    /// The free box, but for one feature in four, which has an interval drawn at random.
    pub fn drawn_wide_box(draws: &mut Draws, features: usize, last: usize) -> CellBox {
        let mut b = drawn_box(draws, features, last);
        for f in 0..features {
            if draws.below(4) > 0 {
                (b.lo[f], b.hi[f]) = (0, last);
            }
        }
        b
    }

    /// A box over features with `last` thresholds.
    pub fn drawn_box(draws: &mut Draws, features: usize, last: usize) -> CellBox {
        let mut b = CellBox { lo: Vec::new(), hi: Vec::new() };
        for _ in 0..features {
            let ends = [draws.below(last + 1), draws.below(last + 1)];
            b.lo.push(ends[0].min(ends[1]));
            b.hi.push(ends[0].max(ends[1]));
        }
        b
    }

    /// The cell vectors of a box.
    pub fn points(b: &CellBox) -> Vec<Vec<usize>> {
        let mut points = vec![Vec::new()];
        for (&lo, &hi) in b.lo.iter().zip(&b.hi) {
            let longer =
                |cells: Vec<usize>| (lo..=hi).map(move |cell| [cells.as_slice(), &[cell]].concat());
            points = points.into_iter().flat_map(longer).collect();
        }
        points
    }

    /// What the plain way knows of a box after its passes.
    struct Plain {
        /// The bound of the box less the need of the class.
        over: i64,
        /// For each feature, the trees that take part.
        taking: Vec<Vec<usize>>,
        /// The leaves reached in each tree, and the value of each leaf.
        reached: Vec<Vec<usize>>,
        value: Vec<i64>,
    }

    /// The question `over` in the plain way, as section 5 of `docs/SPEC.md` says it: every feature
    /// and every tree looked through again, and a number for each cell. `part` has, for a feature
    /// and a leaf, the number that the program has in the place `part` of the pair of the tree and
    /// the feature.
    fn plain(
        model: &Model,
        advantage: &[i128],
        least: i128,
        b: &CellBox,
        rate: i64,
        part: &mut [Vec<i64>],
    ) -> Plain {
        // the largest power of two with which the sum is below 2^32; the integers are rounded up
        let largest = |tree| model.leaves_of(tree).map(|leaf| advantage[leaf].abs()).max().unwrap();
        let sum: i128 = (0..model.trees.len()).map(largest).sum();
        let mut scale = 32;
        let scaled = |value: i128, scale: i32| {
            if scale >= 0 {
                value << scale
            } else {
                -(-value).div_euclid(1 << -scale)
            }
        };
        while sum >= 1 << (32 - scale) {
            scale -= 1;
        }
        let of_leaf = |leaf: usize| scaled(advantage[leaf], scale) as i64;

        // The trees whose leaves reached differ, and for each feature those of them with a test on
        // it that has leaves reached on both sides.
        let reached = |tree: usize| -> Vec<usize> {
            model.leaves_of(tree).filter(|&leaf| model.leaves[leaf].cells.meets(b)).collect()
        };
        let reached: Vec<Vec<usize>> = (0..model.trees.len()).map(reached).collect();
        let mut need = scaled(least, scale) as i64;
        let mut differ = Vec::new();
        for (tree, leaves) in reached.iter().enumerate() {
            if leaves.iter().any(|&leaf| of_leaf(leaf) != of_leaf(leaves[0])) {
                differ.push(tree);
            } else {
                need -= of_leaf(leaves[0]);
            }
        }
        let told_apart = |tree: usize, f: usize| {
            let on = |side: bool, node| {
                reached[tree].iter().any(|&leaf| model.leaves[leaf].path.contains(&(node, side)))
            };
            model.trees[tree].iter().enumerate().any(|(node, test)| {
                matches!(test, Node::Test { feature, .. } if *feature == f)
                    && on(true, node)
                    && on(false, node)
            })
        };
        let mut taking: Vec<Vec<usize>> = Vec::new();
        for f in 0..model.thresholds.len() {
            taking.push(differ.iter().copied().filter(|&tree| told_apart(tree, f)).collect());
        }

        // A feature has numbers if two trees take part or more. The parts of a tree and a feature
        // are moved by one number: that of the first leaf reached becomes zero.
        let mut value = vec![0; model.leaves.len()];
        for &tree in &differ {
            reached[tree].iter().for_each(|&leaf| value[leaf] = of_leaf(leaf));
        }
        for (list, part) in taking.iter().zip(part.iter_mut()).filter(|(list, _)| list.len() > 1) {
            for &tree in list {
                let first = part[reached[tree][0]];
                for &leaf in &reached[tree] {
                    part[leaf] -= first;
                    value[leaf] += part[leaf];
                }
            }
        }

        let mut before: Option<i64> = None;
        let over = loop {
            let mut bound = 0;
            for (f, list) in taking.iter().enumerate().filter(|(_, list)| list.len() > 1) {
                let count = list.len() as i64;
                let mut multiplier = vec![vec![0; b.hi[f] + 1]; list.len()];
                for cell in b.lo[f]..=b.hi[f] {
                    let gives = |&tree: &usize| {
                        let with_cell =
                            reached[tree].iter().filter(|&&leaf| has(model, leaf, f, cell));
                        let given =
                            with_cell.map(|&leaf| (value[leaf] - part[f][leaf]).clamp(-FAR, FAR));
                        given.max().unwrap()
                    };
                    let gives: Vec<i64> = list.iter().map(gives).collect();
                    let mean = gives.iter().sum::<i64>().div_euclid(count);
                    for (of_tree, given) in multiplier.iter_mut().zip(gives) {
                        of_tree[cell] = mean - given;
                    }
                }
                for (&tree, multiplier) in list.iter().zip(&multiplier) {
                    for &leaf in &reached[tree] {
                        let cells = (b.lo[f]..=b.hi[f]).filter(|&cell| has(model, leaf, f, cell));
                        let new = cells.map(|cell| multiplier[cell]).max().unwrap();
                        value[leaf] += new - part[f][leaf];
                        part[f][leaf] = new;
                    }
                }
                bound += count - 1;
            }
            let most = |&tree: &usize| reached[tree].iter().map(|&leaf| value[leaf]).max().unwrap();
            bound += differ.iter().map(most).sum::<i64>();
            if need > bound || before.is_some_and(|last| rate * (last - bound) <= bound - need) {
                break bound - need;
            }
            before = Some(bound);
        };
        Plain { over, taking, reached, value }
    }

    /// Whether the box of a leaf has a cell of a feature.
    fn has(model: &Model, leaf: usize, f: usize, cell: usize) -> bool {
        let cells = &model.leaves[leaf].cells;
        cells.lo[f] <= cell && cell <= cells.hi[f]
    }

    impl Plain {
        /// The most that the trees that take part on a feature can give together on a cell of the
        /// box, without the numbers of the feature.
        fn given(&self, model: &Model, part: &[Vec<i64>], f: usize, cell: usize) -> i64 {
            let own = |leaf: usize| if self.taking[f].len() > 1 { part[f][leaf] } else { 0 };
            let of_tree = |&tree: &usize| {
                let with_cell =
                    self.reached[tree].iter().filter(|&&leaf| has(model, leaf, f, cell));
                with_cell.map(|&leaf| self.value[leaf] - own(leaf)).max().unwrap()
            };
            self.taking[f].iter().map(of_tree).sum()
        }

        fn most(&self, tree: usize) -> i64 {
            self.reached[tree].iter().map(|&leaf| self.value[leaf]).max().unwrap()
        }

        /// `narrow` in the plain way: what is left of the box, and the point.
        fn narrow(
            &self,
            model: &Model,
            part: &[Vec<i64>],
            b: &CellBox,
        ) -> Option<(CellBox, Vec<usize>)> {
            let (mut left, mut point) = (b.clone(), b.lo.clone());
            for (f, list) in self.taking.iter().enumerate().filter(|(_, list)| !list.is_empty()) {
                let most: i64 = list.iter().map(|&tree| self.most(tree)).sum();
                let units = list.len() as i64 - 1;
                let given = |cell: usize| self.given(model, part, f, cell);
                let enough = |&cell: &usize| self.over - units - most + given(cell) >= 0;
                let kept: Vec<usize> = (b.lo[f]..=b.hi[f]).filter(enough).collect();
                (left.lo[f], left.hi[f]) = (*kept.first()?, *kept.last()?);
                let peak = (left.lo[f]..=left.hi[f]).map(given).max().unwrap();
                point[f] = (left.lo[f]..=left.hi[f]).find(|&cell| given(cell) == peak).unwrap();
            }
            Some((left, point))
        }

        /// `cuts` in the plain way.
        fn cuts(&self, model: &Model, part: &[Vec<i64>], left: &CellBox) -> Vec<Cut> {
            let mut all = Vec::new();
            for (f, list) in self.taking.iter().enumerate() {
                let (lo, hi) = (left.lo[f], left.hi[f]);
                let most = |from: usize, to: usize| {
                    (from..=to).map(|cell| self.given(model, part, f, cell)).max().unwrap()
                };
                let loss = |cell: usize| most(lo, hi) - most(lo, cell - 1).min(most(cell, hi));
                // the cells where a leaf of one of the trees begins
                let begins = |&cell: &usize| {
                    let mut leaves = list.iter().flat_map(|&tree| model.leaves_of(tree));
                    leaves.any(|leaf| model.leaves[leaf].cells.lo[f] == cell)
                };
                let cells: Vec<usize> = (lo + 1..=hi).filter(begins).collect();
                let Some(least) = cells.iter().map(|&cell| loss(cell)).min() else {
                    continue;
                };
                let ties: Vec<usize> =
                    cells.into_iter().filter(|&cell| loss(cell) == least).collect();
                all.push(Cut {
                    alone: list.len() == 1,
                    loss: least,
                    trees: Reverse(list.len()),
                    feature: f,
                    cell: ties[ties.len() / 2],
                });
            }
            all.sort_by_key(|cut| (cut.alone, cut.loss, cut.trees, cut.feature));
            all
        }
    }

    /// Asks about boxes of models drawn at random, each time from multipliers drawn at random. A
    /// box that is cut must hold no solution, which is looked for among all its cell vectors. The
    /// solutions of a box that is not cut must all be in what is left of it, and the cuts inside it.
    /// All that the program says, and the multipliers that it leaves, must be those of the plain
    /// way. It returns the boxes with a solution, those with none that are cut, and those with none
    /// that are not; then, of the boxes not cut, those made smaller and those that have nothing left.
    fn asked(features: usize, last: usize, value: fn(&mut Draws) -> i128) -> [usize; 5] {
        let mut draws = Draws(features as u64);
        let mut counts = [0; 5];
        for number in 0..300 {
            let model = drawn(&mut draws, features, last, 1 + number % 7, value);
            let class = 1 - model.class;
            let model = model.against(class);
            let advantage: Vec<i128> = model
                .leaves
                .iter()
                .map(|leaf| leaf.values[class] - leaf.values[1 - class])
                .collect();
            // the first class wins the ties
            let least = class as i128;
            let mut multipliers = Multipliers::new(&model, &advantage, least);
            for turn in 0..40 {
                let b = drawn_box(&mut draws, features, last);
                let is_solution = |cells: &Vec<usize>| {
                    model.reach(cells).iter().map(|&leaf| advantage[leaf]).sum::<i128>() >= least
                };
                let solutions: Vec<Vec<usize>> =
                    points(&b).into_iter().filter(is_solution).collect();
                for part in &mut multipliers.part {
                    *part = draws.below(1 << 30) as i64 * 256 - FAR * 2;
                }
                let pairs = |multipliers: &Multipliers| -> Vec<Vec<i64>> {
                    let mut part = vec![vec![0; model.leaves.len()]; features];
                    for tree in 0..model.trees.len() {
                        for pair in &multipliers.pairs[multipliers.of_tree[tree].clone()] {
                            for (number, leaf) in model.leaves_of(tree).enumerate() {
                                part[pair.feature][leaf] = multipliers.part[pair.first + number];
                            }
                        }
                    }
                    part
                };
                let mut part = pairs(&multipliers);
                let profile = model.profile(&b);
                let rate = [RATE, 30][turn % 2];
                let reached = |tree, leaves: &mut Vec<usize>| {
                    leaves.extend(model.leaves_of(tree).filter(|&leaf| profile.contains(leaf)));
                };
                let over = multipliers.over(&b, model.trees.len(), reached, rate);
                assert!(over >= 0 || solutions.is_empty(), "{number} {b:?}");
                let plain = plain(&model, &advantage, least, &b, rate, &mut part);
                assert_eq!(plain.over, over, "{number} {b:?}");
                assert_eq!(part, pairs(&multipliers), "{number} {b:?}");
                assert!(multipliers.part.iter().all(|part| part.abs() <= 4 * FAR));
                let place = if solutions.is_empty() { 1 + usize::from(over >= 0) } else { 0 };
                counts[place] += 1;
                if over < 0 {
                    continue;
                }

                let narrow = multipliers.narrow(over).map(|(left, point)| (left.clone(), point));
                assert_eq!(narrow, plain.narrow(&model, &part, &b), "{number} {b:?}");
                let Some((left, _)) = narrow else {
                    assert!(solutions.is_empty(), "{number} {b:?}");
                    counts[4] += 1;
                    continue;
                };
                let inside = |cells: &Vec<usize>| {
                    (0..features).all(|f| left.lo[f] <= cells[f] && cells[f] <= left.hi[f])
                };
                assert!(solutions.iter().all(inside), "{number} {b:?} {left:?}");
                counts[3] += usize::from(left != b);
                assert_eq!(multipliers.cuts(), plain.cuts(&model, &part, &left), "{number} {b:?}");
                assert_eq!(part, pairs(&multipliers), "{number} {b:?}");
            }
        }
        counts
    }

    #[test]
    fn a_box_that_is_cut_holds_no_solution_and_the_numbers_are_those_of_the_plain_way() {
        let small = |draws: &mut Draws| draws.below(4) as i128;
        // a large integer and a small one, so that the scale rounds them
        let large = |draws: &mut Draws| ((draws.below(4) as i128) << 80) + draws.below(3) as i128;
        // On one feature a pass brings the bound to the largest sum of a point. With integers that
        // the scale does not round, every box with no solution is cut; with those that it rounds
        // some are left.
        let [solutions, cut, left, ..] = asked(1, 9, small);
        assert!(solutions > 3_000 && cut > 3_000 && left == 0, "{solutions} {cut} {left}");
        let [_, cut, left, ..] = asked(1, 9, large);
        assert!(0 < left && left < cut);
        // On more features some are not cut, and the search opens them.
        let mut nothing_left = 0;
        for [solutions, cut, left, smaller, nothing] in [asked(2, 5, small), asked(3, 3, large)] {
            println!(
                "{solutions} boxes with a solution; with none, {cut} cut and {left} not cut; of those \
                 not cut {smaller} made smaller, and {nothing} with nothing left"
            );
            assert!(solutions > 3_000 && cut > 2_000 && 0 < left && 5 * left < cut);
            assert!(smaller > 1_000);
            nothing_left += nothing;
        }
        assert!(nothing_left > 10);
    }

    /// The bound of a box does not depend on a number added to all the parts of a tree and a
    /// feature; and, box after box, the parts stay near zero.
    #[test]
    fn the_multipliers_do_not_move_away_from_zero() {
        let mut draws = Draws(5);
        let model = drawn(&mut draws, 3, 5, 20, |draws| draws.below(4) as i128);
        let model = model.against(1 - model.class);
        let advantage: Vec<i128> =
            model.leaves.iter().map(|leaf| leaf.values[1] - leaf.values[0]).collect();
        let mut multipliers = Multipliers::new(&model, &advantage, 0);
        let mut farthest = 0;
        for _ in 0..20_000 {
            let b = drawn_box(&mut draws, 3, 5);
            let profile = model.profile(&b);
            multipliers.over(
                &b,
                model.trees.len(),
                |tree, leaves| {
                    leaves.extend(model.leaves_of(tree).filter(|&leaf| profile.contains(leaf)));
                },
                RATE,
            );
            farthest = farthest.max(multipliers.part.iter().map(|part| part.abs()).max().unwrap());
        }
        println!("{farthest}");
        assert!(farthest < 1 << BITS, "{farthest}");
    }
}
