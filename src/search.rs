//! The search of the oracle for one class (`oracle.rs`), laid out for speed: what it visits, and in
//! which order, is said in section 5 of `docs/SPEC.md`.
//!
//! The leaves of each tree are in the order in which they are tried, by decreasing advantage and
//! then by index, and those that a box reaches are the bits of one word: the first one has the
//! largest advantage, the last one the smallest. The features are in the order of their thresholds,
//! those with more thresholds first, and a box is the row of its ends (`learnt.rs`).

mod halves;

use self::halves::Silent;
use crate::learnt::{Frame, Learnt};
use crate::model::{CellBox, Model};
use crate::multipliers::Multipliers;
use crate::oracle::Integer;

/// The leaves of a tree that a box reaches. A tree has at most as many leaves as a word has bits:
/// an instance with a larger one is refused when it is read (`model::MOST_LEAVES`).
type Word = u32;

/// In the place of the number of the leaves of a tree, where they do not differ in advantage.
const SAME: u8 = u8::MAX;

/// A state with no solution is kept for the searches to come if it took this many states inside it
/// to know it.
const WORTH: u64 = 2;

/// The passes that the search by halves may make on a state, for each state that the search has
/// visited inside it: so it takes at most a few times the time that the search has taken.
const PASSES: u64 = 3;

/// A state searched by halves, where the search goes on, is searched by halves again when the search
/// has visited this many times the states inside it.
const AGAIN: u64 = 4;

/// The search for one class.
pub struct Search<T> {
    /// The model of the class against that of the sample, and the class in it.
    model: Model,
    class: usize,
    frame: Frame,
    /// The slots of a tree, one for each of its leaves and as many as the leaves of the largest.
    slots: usize,
    /// For each slot, the advantage of the class in the leaf: its integer minus that of the class
    /// of the sample; the leaf of the model; and the ends of its box that are not zero.
    advantage: Vec<T>,
    leaf: Vec<usize>,
    cuts: Vec<Vec<(usize, u16)>>,
    /// All the leaves of each tree, and those left by each value of each end.
    all: Vec<Word>,
    left: Vec<Left>,
    states: Vec<State<T>>,
}

/// For an end of a box, the leaves that each of its values leaves.
struct Left {
    /// The trees that test the feature; `None` if they are many: then a row has all the trees.
    trees: Option<Vec<usize>>,
    /// For each value of the end a row, with a word for each tree.
    rows: Vec<Word>,
}

/// A state of the search: a box and the leaves that it reaches. In a tree already decided the box
/// reaches the leaf chosen and no other.
#[derive(Clone)]
struct State<T> {
    ends: Vec<u16>,
    reached: Vec<Word>,
    /// For each tree, the number of the leaves reached, or `SAME`.
    counts: Vec<u8>,
    /// The largest and the smallest sum of advantages over one leaf for each tree.
    largest: T,
    smallest: T,
}

/// What the two bounds of a state say of it.
enum Bound {
    /// No selection of the state is beaten: the state is cut.
    Cut,
    /// Every selection of the state is beaten: the state gives the answer.
    Beaten,
    /// Neither: some tree has leaves that differ in advantage.
    Open,
}

/// The search has visited as many states as it may.
#[derive(Debug)]
pub struct Limit;

/// What says of a state that it holds no solution where its two bounds do not: what is known from
/// the searches before, the better bound, and the search by halves.
pub struct Help<'a> {
    pub multipliers: &'a mut Multipliers,
    pub learnt: &'a mut Learnt,
    /// The states that the search visits inside a state before this is searched by halves.
    pub wait: u64,
}

impl<T: Integer> State<T> {
    fn copy(&mut self, other: &State<T>) {
        self.ends.copy_from_slice(&other.ends);
        self.reached.copy_from_slice(&other.reached);
        self.counts.copy_from_slice(&other.counts);
        (self.largest, self.smallest) = (other.largest, other.smallest);
    }
}

impl<T: Integer> Search<T> {
    /// The search for a class in the model of the class against that of the sample.
    pub fn new(model: Model) -> Search<T> {
        let class = 1 - model.class;
        let frame = Frame::new(&model);

        let trees = model.trees.len();
        let of_tree = |tree| {
            let value = |leaf: usize| {
                let values = &model.leaves[leaf].values;
                T::of(values[class] - values[model.class])
            };
            let mut leaves: Vec<usize> = model.leaves_of(tree).collect();
            leaves.sort_by_key(|&leaf| std::cmp::Reverse(value(leaf)));
            leaves.into_iter().map(move |leaf| (leaf, value(leaf))).collect::<Vec<_>>()
        };
        let sorted: Vec<Vec<(usize, T)>> = (0..trees).map(of_tree).collect();
        let slots = sorted.iter().map(Vec::len).max().unwrap_or(1);
        assert!(slots <= Word::BITS as usize, "a tree with more than {} leaves", Word::BITS);

        let mut advantage = vec![T::ZERO; trees * slots];
        let mut leaf = vec![usize::MAX; trees * slots];
        let mut cuts = vec![Vec::new(); trees * slots];
        let mut all = vec![0; trees];
        for (tree, leaves) in sorted.iter().enumerate() {
            for (place, &(number, value)) in leaves.iter().enumerate() {
                let slot = tree * slots + place;
                (advantage[slot], leaf[slot]) = (value, number);
                all[tree] |= 1 << place;
                let cells = &model.leaves[number].cells;
                let ends = frame.ends(&cells.lo, &cells.hi).enumerate();
                cuts[slot].extend(ends.filter(|&(_, value)| value > 0));
            }
        }

        let mut left = Vec::new();
        for (at, &(_, last)) in frame.0.iter().enumerate() {
            // A leaf stays when the first cell is `v` if its box has a cell from `v` on; and when
            // `v` cells are after the last one, if its box has a cell before those.
            let ends = |slot: usize, side: usize| {
                let of_end = cuts[slot].iter().find(|cut| cut.0 == 2 * at + side);
                of_end.map_or(0, |cut| cut.1)
            };
            let testing: Vec<usize> = (0..trees)
                .filter(|&tree| {
                    (0..sorted[tree].len()).any(|place| {
                        ends(tree * slots + place, 0) + ends(tree * slots + place, 1) > 0
                    })
                })
                .collect();
            let many = 3 * testing.len() > trees;
            let rows_of: Vec<usize> = if many { (0..trees).collect() } else { testing.clone() };
            for side in 0..2 {
                let mut rows = Vec::with_capacity((usize::from(last) + 1) * rows_of.len());
                for value in 0..=last {
                    for &tree in &rows_of {
                        let mut word: Word = 0;
                        for place in 0..sorted[tree].len() {
                            let other = ends(tree * slots + place, 1 - side);
                            word |= Word::from(value + other <= last) << place;
                        }
                        rows.push(word);
                    }
                }
                left.push(Left { trees: (!many).then(|| testing.clone()), rows });
            }
        }

        let state = State {
            ends: vec![0; 2 * frame.0.len()],
            reached: all.clone(),
            counts: vec![0; trees],
            largest: T::ZERO,
            smallest: T::ZERO,
        };
        let states = vec![state; trees + 2];
        Search { model, class, frame, slots, advantage, leaf, cuts, all, left, states }
    }

    /// The order of the ends of the boxes.
    pub fn frame(&self) -> &Frame {
        &self.frame
    }

    /// Whether the class beats the class of the sample with this sum of advantages. The rule of
    /// ties: a class wins a tie against every class of larger index.
    fn beats(&self, sum: T) -> bool {
        if self.class < self.model.class {
            sum >= T::ZERO
        } else {
            sum > T::ZERO
        }
    }

    /// The multipliers of the class, which help its search.
    pub fn multipliers(&self) -> Multipliers {
        let value =
            |leaf: &crate::model::Leaf| leaf.values[self.class] - leaf.values[self.model.class];
        let advantage: Vec<i128> = self.model.leaves.iter().map(value).collect();
        // the least sum of advantages with which the class beats the class of the sample
        let least = i128::from(!self.beats(T::ZERO));
        Multipliers::new(&self.model, &advantage, least)
    }

    /// Of the leaves reached in a tree: their number, or `SAME`, and the largest and the smallest
    /// of their advantages.
    fn count(&self, tree: usize, reached: Word) -> (u8, T, T) {
        let of_tree = &self.advantage[tree * self.slots..(tree + 1) * self.slots];
        let largest = of_tree[reached.trailing_zeros() as usize];
        let smallest = of_tree[(Word::BITS - 1 - reached.leading_zeros()) as usize];
        let count = if largest == smallest { SAME } else { reached.count_ones() as u8 };
        (count, largest, smallest)
    }

    /// Takes away the leaves that do not stay with this value of an end.
    fn restrict(&self, reached: &mut [Word], end: usize, value: u16) {
        let Left { trees, rows } = &self.left[end];
        match trees {
            None => {
                let row = &rows[usize::from(value) * reached.len()..][..reached.len()];
                reached.iter_mut().zip(row).for_each(|(word, left)| *word &= left);
            }
            Some(trees) => {
                let row = &rows[usize::from(value) * trees.len()..][..trees.len()];
                trees.iter().zip(row).for_each(|(&tree, left)| reached[tree] &= left);
            }
        }
    }

    /// The state of a box.
    fn state_of(&self, lo: &[usize], hi: &[usize], state: &mut State<T>) {
        state.reached.copy_from_slice(&self.all);
        for (end, value) in self.frame.ends(lo, hi).enumerate() {
            state.ends[end] = value;
            if value > 0 {
                self.restrict(&mut state.reached, end, value);
            }
        }
        (state.largest, state.smallest) = (T::ZERO, T::ZERO);
        for tree in 0..self.all.len() {
            let (count, largest, smallest) = self.count(tree, state.reached[tree]);
            state.counts[tree] = count;
            state.largest = state.largest + largest;
            state.smallest = state.smallest + smallest;
        }
    }

    /// The first state: the box asked. It returns its ends.
    pub fn start(&mut self, b: &CellBox) -> &[u16] {
        let mut states = std::mem::take(&mut self.states);
        self.state_of(&b.lo, &b.hi, &mut states[0]);
        self.states = states;
        &self.states[0].ends
    }

    /// The state after the choice of a leaf, by its slot. The box is intersected with that of the
    /// leaf, so the leaves that the smaller box reaches in the other trees are those compatible
    /// with the choice. The sums change only by the trees whose leaves have changed.
    fn choose(&self, state: &State<T>, slot: usize, inside: &mut State<T>) {
        self.shrink(state, self.cuts[slot].iter().copied(), inside);
    }

    /// The state of the part of a box between other ends, where these are within its own.
    fn shrink(
        &self,
        state: &State<T>,
        ends: impl Iterator<Item = (usize, u16)>,
        inside: &mut State<T>,
    ) {
        inside.copy(state);
        for (end, value) in ends {
            if value > state.ends[end] {
                inside.ends[end] = value;
                self.restrict(&mut inside.reached, end, value);
            }
        }
        for tree in 0..self.all.len() {
            if inside.reached[tree] != state.reached[tree] {
                let (count, largest, smallest) = self.count(tree, inside.reached[tree]);
                let (_, largest_before, smallest_before) = self.count(tree, state.reached[tree]);
                inside.counts[tree] = count;
                inside.largest = inside.largest + largest - largest_before;
                inside.smallest = inside.smallest + smallest - smallest_before;
            }
        }
    }

    /// The bounds of a state: the largest and the smallest sum of advantages over one leaf for
    /// each tree, among the leaves that its box reaches.
    fn bound(&self, state: &State<T>) -> Bound {
        if !self.beats(state.largest) {
            Bound::Cut
        } else if self.beats(state.smallest) {
            Bound::Beaten
        } else {
            Bound::Open
        }
    }

    /// The tree that an open state tries: one with the fewest leaves among those whose leaves
    /// differ in advantage, the first of them.
    fn next(&self, state: &State<T>) -> usize {
        let fewest = state.counts.iter().fold(SAME, |fewest, &count| fewest.min(count));
        assert!(fewest != SAME, "leaves that differ");
        state.counts.iter().position(|&count| count == fewest).expect("the fewest")
    }

    /// The leaves of the model that a state reaches in a tree, for the multipliers.
    fn leaves<'a>(&'a self, state: &'a State<T>) -> impl Fn(usize, &mut Vec<usize>) + 'a {
        |tree, leaves| {
            let mut word = state.reached[tree];
            while word != 0 {
                leaves.push(self.leaf[tree * self.slots + word.trailing_zeros() as usize]);
                word &= word - 1;
            }
        }
    }

    /// The box of a state, over the features of the model.
    fn cells(&self, state: &State<T>) -> CellBox {
        let mut b = self.model.free_box();
        for (at, &(f, _)) in self.frame.0.iter().enumerate() {
            b.lo[f] = usize::from(state.ends[2 * at]);
            b.hi[f] -= usize::from(state.ends[2 * at + 1]);
        }
        b
    }

    /// The answer of the first state: the least cell vector of a box whose points are solutions,
    /// all of them, if there is one among the points of the box. `left` is the number of the states
    /// that the search may still visit. With a help, a state that is known to hold no solution, or
    /// that the multipliers cut, is not opened, and one that the search by halves finds to hold none is
    /// left: the search would find nothing more in it.
    pub fn descend(
        &mut self,
        left: &mut u64,
        help: Option<&mut Help>,
    ) -> Result<Option<Vec<usize>>, Limit> {
        let mut states = std::mem::take(&mut self.states);
        let answer = self.descend_from(&mut states, left, help);
        self.states = states;
        answer
    }

    fn descend_from(
        &self,
        states: &mut [State<T>],
        left: &mut u64,
        mut help: Option<&mut Help>,
    ) -> Result<Option<Vec<usize>>, Limit> {
        if *left == 0 {
            return Err(Limit);
        }
        *left -= 1;
        let (state, inside) = states.split_first_mut().expect("a state for each choice");
        match self.bound(state) {
            Bound::Cut => return Ok(None),
            Bound::Beaten => return Ok(Some(self.cells(state).lo)),
            Bound::Open => {}
        }
        if let Some(Help { multipliers, learnt, .. }) = help.as_deref_mut() {
            // Where a solution is known the bound cannot cut: it is not tried.
            if !learnt.holds_one(&state.ends) {
                if learnt.holds_none(&state.ends) {
                    return Ok(None);
                }
                if multipliers.cut(&self.cells(state), self.all.len(), self.leaves(state)) {
                    learnt.none_in(&state.ends);
                    return Ok(None);
                }
            }
        }
        let before = *left;
        let mut wait = help.as_deref().map_or(u64::MAX, |help| help.wait);
        let tree = self.next(state);
        let mut word = state.reached[tree];
        while word != 0 {
            let slot = tree * self.slots + word.trailing_zeros() as usize;
            word &= word - 1;
            self.choose(state, slot, &mut inside[0]);
            let found = self.descend_from(inside, left, help.as_deref_mut())?;
            if found.is_some() {
                return Ok(found);
            }
            // Many states inside this one, and no solution: the leaves that are left may hold none too.
            let visited = before - *left;
            if word == 0 || visited < wait {
                continue;
            }
            if let Some(Help { multipliers, learnt, .. }) = help.as_deref_mut() {
                wait = AGAIN * visited;
                if learnt.holds_one(&state.ends) {
                    continue;
                }
                match self.halves(state, multipliers, &mut (PASSES * visited)) {
                    Ok(None) => {
                        learnt.none_in(&state.ends);
                        return Ok(None);
                    }
                    Ok(Some(cells)) => self.learn(&cells, &mut inside[0], learnt),
                    Err(Silent) => {}
                }
            }
        }
        // The states of the leaves cover the box: it holds no solution. This is kept if it has
        // taken some work.
        if let Some(Help { learnt, .. }) = help {
            if before - *left >= WORTH {
                learnt.none_in(&state.ends);
            }
        }
        Ok(None)
    }

    /// Keeps the answer of a question about the box of these ends: a solution, or that there is none.
    pub fn keep(&mut self, ends: &[u16], answer: Option<&Vec<usize>>, learnt: &mut Learnt) {
        match answer {
            Some(cells) => {
                let mut scratch = self.states.pop().expect("a state");
                self.learn(cells, &mut scratch, learnt);
                self.states.push(scratch);
            }
            None => {
                if !learnt.holds_none(ends) {
                    learnt.none_in(ends);
                }
            }
        }
    }

    /// Keeps a solution, with all the points that reach the same leaves: they are the box in which
    /// the boxes of these leaves meet.
    fn learn(&self, cells: &[usize], scratch: &mut State<T>, learnt: &mut Learnt) {
        self.state_of(cells, cells, scratch);
        assert!(self.beats(scratch.largest), "an answer that is no solution");
        if !learnt.holds_one(&scratch.ends) {
            scratch.ends.fill(0);
            for (tree, word) in scratch.reached.iter().enumerate() {
                for &(end, value) in &self.cuts[tree * self.slots + word.trailing_zeros() as usize]
                {
                    scratch.ends[end] = scratch.ends[end].max(value);
                }
            }
            learnt.all_in(&scratch.ends);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::halves::Silent;
    use super::{Help, Search, State, SAME};
    use crate::learnt::Learnt;
    use crate::model::{CellBox, Model};
    use crate::multipliers::tests::{drawn, drawn_box, drawn_close, drawn_wide_box, points, Draws};
    use crate::oracle::Integer;

    fn small(draws: &mut Draws) -> i128 {
        draws.below(4) as i128
    }

    /// An integer beyond 64 bits.
    fn large(draws: &mut Draws) -> i128 {
        ((draws.below(4) as i128) << 80) + draws.below(3) as i128
    }

    /// The advantage of the class of a search in each leaf of its model.
    fn advantage<T: Integer>(search: &Search<T>) -> Vec<i128> {
        let model = &search.model;
        let of = |leaf: usize| {
            let values = &model.leaves[leaf].values;
            values[search.class] - values[model.class]
        };
        (0..model.leaves.len()).map(of).collect()
    }

    /// The state must be that of its box: the leaves whose boxes meet it, looked for one by one, in
    /// each tree by decreasing advantage and then by index; their number; and the two sums.
    fn is_that_of_its_box<T: Integer>(search: &Search<T>, state: &State<T>) {
        let (model, advantage) = (&search.model, advantage(search));
        let b = search.cells(state);
        assert!(search.frame.ends(&b.lo, &b.hi).eq(state.ends.iter().copied()));
        let (mut largest, mut smallest) = (0, 0);
        for tree in 0..model.trees.len() {
            let mut leaves: Vec<usize> = model.leaves_of(tree).collect();
            leaves.sort_by_key(|&leaf| (-advantage[leaf], leaf));
            let meets = |place: usize| model.leaves[leaves[place]].cells.meets(&b);
            let reached: Vec<usize> = (0..leaves.len()).filter(|&place| meets(place)).collect();
            let word = reached.iter().fold(0, |word, place| word | 1 << place);
            assert_eq!(state.reached[tree], word, "{b:?}");
            let of = |place: usize| advantage[leaves[place]];
            let (most, least) = (of(reached[0]), of(reached[reached.len() - 1]));
            let count = if most == least { SAME } else { reached.len() as u8 };
            assert_eq!(state.counts[tree], count, "{b:?}");
            (largest, smallest) = (largest + most, smallest + least);
        }
        assert!(state.largest == T::of(largest) && state.smallest == T::of(smallest), "{b:?}");
    }

    /// From boxes drawn at random down to a box where no tree has a choice, by leaves drawn at
    /// random: `choose` counts again only the trees whose leaves have changed.
    fn go_down<T: Integer>(value: fn(&mut Draws) -> i128) -> usize {
        let mut draws = Draws(11);
        let mut states = 0;
        for number in 0..300 {
            let (features, last) = [(1, 9), (2, 5), (5, 3)][number % 3];
            let model = drawn(&mut draws, features, last, 1 + number % 40, value);
            let mut search = Search::<T>::new(model.against(1 - model.class));
            for _ in 0..20 {
                search.start(&drawn_box(&mut draws, features, last));
                let mut state = search.states[0].clone();
                is_that_of_its_box(&search, &state);
                loop {
                    let several = |&tree: &usize| state.reached[tree].count_ones() > 1;
                    let trees: Vec<usize> = (0..state.reached.len()).filter(several).collect();
                    if trees.is_empty() {
                        break;
                    }
                    let tree = trees[draws.below(trees.len())];
                    let reached = |&place: &usize| state.reached[tree] >> place & 1 == 1;
                    let places: Vec<usize> = (0..search.slots).filter(reached).collect();
                    let place = places[draws.below(places.len())];
                    let mut inside = search.states[1].clone();
                    search.choose(&state, tree * search.slots + place, &mut inside);
                    is_that_of_its_box(&search, &inside);
                    assert_eq!(inside.reached[tree], 1 << place);
                    state = inside;
                    states += 1;
                }
            }
        }
        states
    }

    #[test]
    fn a_state_is_that_of_its_box() {
        let states = [go_down::<i64>(small), go_down::<i128>(large)];
        assert!(states.iter().all(|&states| states > 10_000), "{states:?}");
    }

    /// Questions about boxes drawn at random, with the help from the first state, and a search by
    /// halves after a few states. The answers are those of the search alone; what has been asked is
    /// known afterwards; and all that is known is true, which is looked for among the points.
    fn asked<T: Integer>(value: fn(&mut Draws) -> i128) -> [usize; 3] {
        let mut draws = Draws(12);
        let mut counts = [0; 3];
        for number in 0..300 {
            let (features, last) = [(1, 9), (2, 5), (3, 3), (6, 1)][number % 4];
            let model = if number % 8 < 4 {
                drawn(&mut draws, features, last, 1 + number % 12, value)
            } else {
                drawn_close(&mut draws, features, last, 1 + number % 30, value)
            };
            let mut search = Search::<T>::new(model.against(1 - model.class));
            let mut learnt = Learnt::new(search.frame(), Learnt::MOST);
            let mut multipliers = search.multipliers();
            let advantage = advantage(&search);
            let least = i128::from(search.class > search.model.class);
            let beats = |model: &Model, cells: &Vec<usize>| {
                model.reach(cells).iter().map(|&leaf| advantage[leaf]).sum::<i128>() >= least
            };
            for turn in 0..40 {
                let b = [drawn_box, drawn_wide_box][turn / 5 % 2](&mut draws, features, last);
                let solution = points(&b).iter().any(|cells| beats(&search.model, cells));
                let ends = search.start(&b).to_vec();
                let (none, one) = (learnt.holds_none(&ends), learnt.holds_one(&ends));
                assert!(!(none && solution) && !(one && !solution), "{number} {b:?}");
                counts[2] += usize::from(none || one);

                let alone = search.descend(&mut u64::MAX.clone(), None).unwrap();
                let wait = [0, 1, 2, 5, u64::MAX][turn % 5];
                let help = &mut Help { multipliers: &mut multipliers, learnt: &mut learnt, wait };
                let answer = search.descend(&mut u64::MAX.clone(), Some(help)).unwrap();
                assert_eq!(answer, alone, "{number} {b:?}");
                assert_eq!(answer.is_some(), solution, "{number} {b:?}");
                counts[usize::from(solution)] += 1;

                search.keep(&ends, answer.as_ref(), &mut learnt);
                assert_eq!(learnt.holds_none(&ends), !solution, "{number} {b:?}");
                assert_eq!(learnt.holds_one(&ends), solution, "{number} {b:?}");
                if let Some(cells) = answer {
                    // every point that reaches the leaves of the answer is known to be a solution
                    assert!(cells.iter().zip(&b.lo).all(|(cell, lo)| cell >= lo));
                    let leaves = search.model.reach(&cells);
                    for cells in points(&search.model.free_box()) {
                        if search.model.reach(&cells) == leaves {
                            assert!(beats(&search.model, &cells));
                            let point: Vec<u16> = search.frame().ends(&cells, &cells).collect();
                            assert!(learnt.holds_one(&point), "{number} {cells:?}");
                        }
                    }
                }
            }
            // what is known of every point, at the end
            for cells in points(&search.model.free_box()) {
                let point: Vec<u16> = search.frame().ends(&cells, &cells).collect();
                let solution = beats(&search.model, &cells);
                assert!(!(solution && learnt.holds_none(&point)), "{number} {cells:?}");
                assert!(!(!solution && learnt.holds_one(&point)), "{number} {cells:?}");
            }
        }
        counts
    }

    #[test]
    fn what_is_kept_of_the_questions_is_true() {
        for counts in [asked::<i64>(small), asked::<i128>(large)] {
            println!("{counts:?} boxes with no solution, with one, and known before the question");
            assert!(counts.iter().all(|&count| count > 3_000));
        }
    }

    /// The search by halves of boxes drawn at random, in ensembles where the vote is close. A solution
    /// that it finds must be one, and lie in the box; if it finds none there must be none, which is
    /// looked for among the points. It returns the boxes where it has found one, those where it has
    /// found none, and those where it was silent, with ten passes at most and with no limit; then the
    /// boxes that have taken more than fifty passes.
    fn halved<T: Integer>(value: fn(&mut Draws) -> i128) -> [usize; 5] {
        let mut draws = Draws(13);
        let mut counts = [0; 5];
        for number in 0..400 {
            let (features, last) = [(2, 6), (3, 4), (5, 2), (8, 1)][number % 4];
            let model = drawn_close(&mut draws, features, last, 1 + number % 50, value);
            let mut search = Search::<T>::new(model.against(1 - model.class));
            let mut multipliers = search.multipliers();
            let advantage = advantage(&search);
            let least = i128::from(search.class > search.model.class);
            for turn in 0..20 {
                let b = drawn_wide_box(&mut draws, features, last);
                let beats = |cells: &Vec<usize>| {
                    let leaves = search.model.reach(cells);
                    leaves.iter().map(|&leaf| advantage[leaf]).sum::<i128>() >= least
                };
                let solutions: Vec<Vec<usize>> = points(&b).into_iter().filter(beats).collect();
                search.start(&b);
                let most = [u64::MAX, 10][turn % 2];
                let mut passes = most;
                match search.halves(&search.states[0], &mut multipliers, &mut passes) {
                    Ok(Some(cells)) => {
                        assert!(solutions.contains(&cells), "{number} {b:?} {cells:?}");
                        counts[0] += 1;
                    }
                    Ok(None) => {
                        assert!(solutions.is_empty(), "{number} {b:?} {solutions:?}");
                        counts[1] += 1;
                    }
                    Err(Silent) => counts[if most == 10 { 2 } else { 3 }] += 1,
                }
                counts[4] += usize::from(most - passes > 50);
            }
        }
        counts
    }

    #[test]
    fn the_search_by_halves_finds_a_solution_exactly_when_there_is_one() {
        let [exact, rounded] = [halved::<i64>(small), halved::<i128>(large)];
        println!("{exact:?} {rounded:?} boxes, as `halved` says");
        for [one, none, silent, _, long] in [exact, rounded] {
            assert!(one > 1_000 && none > 1_000 && silent > 500 && long > 300);
        }
        // Small integers are not rounded: there the search by halves always knows, if it has time.
        assert!(exact[3] == 0 && rounded[3] > 0);
    }

    /// With no feature a box is a point, and the first state says all.
    #[test]
    fn no_feature() {
        let text = r#"{"id":"none","thresholds":[],"trees":[[{"v":[1,2]}]],"cells":[]}"#;
        let model = Model::parse(text).unwrap();
        assert_eq!(model.class, 1);
        let mut search = Search::<i64>::new(model.against(0));
        assert!(search.start(&CellBox { lo: Vec::new(), hi: Vec::new() }).is_empty());
        assert!(search.descend(&mut 1, None).unwrap().is_none());
    }
}
