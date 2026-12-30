//! The oracle: asked whether a box is a reason, it answers that it is one, or it returns a
//! counterexample, here always one leaf for each tree, that lies in the box.
//!
//! An oracle is exact, always answers, and answers as a function of the box alone. There are
//! two. `Enumerate` goes through the cell vectors of the box, and is the ground truth on small
//! ensembles. `Branch` decides the programs of the appendix on the oracle by branch and bound; a
//! search that is long is helped by a better bound (`multipliers.rs`) and, where this is not enough,
//! by a search with an order of its own (`search/halves.rs`); and what it finds of a box, that it
//! holds no solution or that it holds one, is kept for the questions to come (`learnt.rs`), since
//! the boxes of a run are much alike. Why no answer depends on the help, nor on what is kept, is in
//! section 5 of `docs/SPEC.md`.

use crate::learnt::Learnt;
use crate::model::{CellBox, Model};
use crate::multipliers::Multipliers;
use crate::search::{Help, Limit, Search};

pub trait Oracle {
    /// `None` if every point of the box has the class of the sample; otherwise the leaves, one
    /// for each tree, of a point of the box that has another class.
    fn ask(&mut self, model: &Model, b: &CellBox) -> Option<Vec<usize>>;
}

/// The oracle by enumeration: it goes through the cell vectors of the box in lexicographic
/// order, the last feature fastest, and returns the leaves of the first one of another class.
pub struct Enumerate;

impl Oracle for Enumerate {
    fn ask(&mut self, model: &Model, b: &CellBox) -> Option<Vec<usize>> {
        let mut cells = b.lo.clone();
        loop {
            let leaves = model.reach(&cells);
            if model.vote(&leaves) != model.class {
                return Some(leaves);
            }
            // the next cell vector of the box
            let mut f = cells.len();
            loop {
                if f == 0 {
                    return None;
                }
                f -= 1;
                if cells[f] < b.hi[f] {
                    cells[f] += 1;
                    break;
                }
                cells[f] = b.lo[f];
            }
        }
    }
}

/// The oracle by branch and bound. For each class other than that of the sample, in the order
/// of the classes, it looks for a selection, one leaf for each tree, that some point of the box
/// reaches and that the class beats: a solution of the program of the class.
///
/// Its answer is that of its search alone, a function of the box: the least cell vector of the
/// first state, in the order of the search, all of whose points are solutions. On some ensembles
/// the search alone takes hours for one box. So the search of a class stops after `limit` states,
/// and starts again from its first state with a help, which says of some states that they hold no
/// solution: the search alone would enter such a state, find nothing and come back, and now it does
/// not enter it. The state reached at the end is the same, and so is the answer.
pub struct Branch {
    /// The states that the search of a class visits before it is helped; `None` for the search
    /// alone.
    limit: Option<u64>,
    /// The states that a helped search visits inside a state before this is searched by halves;
    /// `None` for never.
    wait: Option<u64>,
    /// Whether what a helped search finds of a box is kept for the questions to come.
    facts: bool,
    /// What is kept for the classes of one model.
    kept: Option<Kept>,
    /// The questions with a search that has reached the limit, and the states that the searches
    /// have visited.
    pub limited: u64,
    pub states: u64,
}

/// What is kept for the classes of a model, made for each when it is first asked.
struct Kept {
    /// The model, by its number.
    model: u64,
    classes: Classes,
}

/// The classes, with the integers in which their searches compute.
pub enum Classes {
    Narrow(Vec<Option<OfClass<i64>>>),
    Wide(Vec<Option<OfClass<i128>>>),
}

/// The search of a class against that of the sample; its multipliers, once needed; and what the
/// searches have learnt.
pub struct OfClass<T> {
    search: Search<T>,
    multipliers: Option<Multipliers>,
    learnt: Learnt,
}

impl Branch {
    /// The states that the search of a class visits before it is helped, in the runs of the
    /// paper.
    pub const LIMIT: u64 = 100;

    /// The states that a helped search visits inside a state before this is searched by halves.
    pub const WAIT: u64 = 10_000;

    /// The oracle of the runs of the paper.
    pub fn new() -> Branch {
        Branch::with_limit(Some(Branch::LIMIT))
    }

    /// The oracle whose searches are helped after `limit` states; with `None`, never.
    pub fn with_limit(limit: Option<u64>) -> Branch {
        let wait = Some(Branch::WAIT);
        Branch { limit, wait, facts: true, kept: None, limited: 0, states: 0 }
    }

    /// The same oracle, whose helped searches visit `wait` states inside a state before this is
    /// searched by halves; with `None`, it never is.
    pub fn with_wait(self, wait: Option<u64>) -> Branch {
        Branch { wait, ..self }
    }

    /// The same oracle, that keeps nothing of what a search finds: each question is answered as
    /// if it were the first.
    pub fn without_facts(self) -> Branch {
        Branch { facts: false, ..self }
    }
}

impl Default for Branch {
    fn default() -> Branch {
        Branch::new()
    }
}

impl Oracle for Branch {
    fn ask(&mut self, model: &Model, b: &CellBox) -> Option<Vec<usize>> {
        // The search computes in 64 bits when the sums of the instance fit in them, as in every
        // instance with the hard vote, and in 128 bits otherwise: the same code for both.
        if model.narrow {
            self.answer::<i64>(model, b)
        } else {
            self.answer::<i128>(model, b)
        }
    }
}

impl Branch {
    /// The answer to a question, with the integers `T` in the search: one class after the other,
    /// up to the first that beats the class of the sample at a point of the box.
    fn answer<T: Integer>(&mut self, model: &Model, b: &CellBox) -> Option<Vec<usize>> {
        if self.kept.as_ref().is_none_or(|kept| kept.model != model.serial) {
            let classes = T::classes(model.class_count());
            self.kept = Some(Kept { model: model.serial, classes });
        }
        let kept = self.kept.as_mut().expect("just made");
        let of_class = T::of_class(&mut kept.classes);
        let mut limited = false;
        let mut found = None;
        for class in (0..model.class_count()).filter(|&class| class != model.class) {
            let OfClass { search, multipliers, learnt } =
                of_class[class].get_or_insert_with(|| {
                    let search = Search::<T>::new(model.against(class));
                    let most = if self.facts { Learnt::MOST } else { 0 };
                    let learnt = Learnt::new(search.frame(), most);
                    OfClass { search, multipliers: None, learnt }
                });
            let ends = search.start(b).to_vec();
            // The class is known to beat that of the sample at no point of the box.
            if learnt.holds_none(&ends) {
                continue;
            }
            let limit = self.limit.unwrap_or(u64::MAX);
            let mut left = limit;
            let answer = search.descend(&mut left, None);
            self.states += limit - left;
            found = answer.unwrap_or_else(|Limit| {
                limited = true;
                let multipliers = multipliers.get_or_insert_with(|| search.multipliers());
                let wait = self.wait.unwrap_or(u64::MAX);
                let mut left = u64::MAX;
                let found = search
                    .descend(&mut left, Some(&mut Help { multipliers, learnt, wait }))
                    .expect("a search with no limit");
                self.states += u64::MAX - left;
                search.keep(&ends, found.as_ref(), learnt);
                found
            });
            if found.is_some() {
                break;
            }
        }
        self.limited += u64::from(limited);
        found.map(|cells| model.reach(&cells))
    }
}

/// The integers in which a search computes: those of 64 bits and those of 128 bits. The
/// integers of an instance are read in 128 bits, and the instance says whether all the sums
/// that a search can make of them fit in 64 (`Model::narrow`).
pub trait Integer:
    Copy + Ord + std::ops::Add<Output = Self> + std::ops::Sub<Output = Self>
{
    const ZERO: Self;

    /// An integer of the instance in this type. One that does not fit stops the program: it is
    /// never cut.
    fn of(value: i128) -> Self;

    /// No class of `count`, and the classes of a model, with these integers.
    fn classes(count: usize) -> Classes;
    fn of_class(classes: &mut Classes) -> &mut Vec<Option<OfClass<Self>>>;
}

impl Integer for i64 {
    const ZERO: i64 = 0;

    fn of(value: i128) -> i64 {
        i64::try_from(value).expect("an integer of an instance whose sums fit in 64 bits")
    }

    fn classes(count: usize) -> Classes {
        Classes::Narrow((0..count).map(|_| None).collect())
    }

    fn of_class(classes: &mut Classes) -> &mut Vec<Option<OfClass<i64>>> {
        match classes {
            Classes::Narrow(classes) => classes,
            Classes::Wide(_) => unreachable!("a model has one kind of integers"),
        }
    }
}

impl Integer for i128 {
    const ZERO: i128 = 0;

    fn of(value: i128) -> i128 {
        value
    }

    fn classes(count: usize) -> Classes {
        Classes::Wide((0..count).map(|_| None).collect())
    }

    fn of_class(classes: &mut Classes) -> &mut Vec<Option<OfClass<i128>>> {
        match classes {
            Classes::Wide(classes) => classes,
            Classes::Narrow(_) => unreachable!("a model has one kind of integers"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Branch, Enumerate, Oracle};
    use crate::model::{CellBox, Model};

    fn boxed(lo: &[usize], hi: &[usize]) -> CellBox {
        CellBox { lo: lo.to_vec(), hi: hi.to_vec() }
    }

    /// The cell vector whose leaves the oracle returns for the box, if it returns any.
    fn answer(oracle: &mut dyn Oracle, model: &Model, b: &CellBox) -> Option<Vec<usize>> {
        let leaves = oracle.ask(model, b)?;
        assert!(model.is_counterexample_in(&leaves, b));
        let mut cells = b.lo.clone();
        loop {
            if model.reach(&cells) == leaves {
                return Some(cells);
            }
            let f =
                (0..cells.len()).rev().find(|&f| cells[f] < b.hi[f]).expect("a point of the box");
            cells[f] += 1;
            cells[f + 1..].copy_from_slice(&b.lo[f + 1..]);
        }
    }

    /// The answer of the oracle by branch and bound. It must be the same from its search alone,
    /// with help from the first state, with help after one, two and three states of the search,
    /// and with the limit of the paper; when a state is searched by halves after no state inside
    /// it, one, two or three; and whether or not the oracle keeps what it finds.
    fn branch(model: &Model, b: &CellBox) -> Option<Vec<usize>> {
        let limits = [None, Some(0), Some(1), Some(2), Some(3), Some(Branch::LIMIT)];
        let limits = limits.map(|limit| (limit, Some(Branch::WAIT)));
        let waits = [0, 1, 2, 3].map(|wait| (Some(0), Some(wait)));
        let oracles = limits.into_iter().chain(waits).flat_map(|(limit, wait)| {
            let oracle = || Branch::with_limit(limit).with_wait(wait);
            [oracle(), oracle().without_facts()]
        });
        let mut answers: Vec<_> = oracles.map(|mut oracle| answer(&mut oracle, model, b)).collect();
        assert!(answers.iter().all(|a| a == &answers[0]), "{}: {answers:?}", model.id);
        answers.swap_remove(0)
    }

    /// The running example of the paper, with the sample z0, of the class A.
    const RUNNING: &str = r#"{"id":"running-example-z0","thresholds":[["2.5","4"],["1","2"]],
        "trees":[[{"f":0,"q":1,"l":1,"r":2},{"v":[9,1]},{"f":1,"q":1,"l":3,"r":4},{"v":[2,8]},{"v":[7,3]}],
                 [{"f":1,"q":2,"l":1,"r":4},{"f":0,"q":2,"l":2,"r":3},{"v":[8,2]},{"v":[3,7]},{"v":[1,9]}],
                 [{"f":0,"q":2,"l":1,"r":4},{"f":1,"q":1,"l":2,"r":3},{"v":[4,6]},{"v":[6,4]},{"v":[2,8]}]],
        "cells":[0,1]}"#;

    /// The six intervals of the cells of a feature with two thresholds.
    const INTERVALS: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];

    /// The boxes over two features with two thresholds each.
    fn boxes() -> impl Iterator<Item = CellBox> {
        let over = |x1: (usize, usize)| {
            INTERVALS.into_iter().map(move |x2| boxed(&[x1.0, x2.0], &[x1.1, x2.1]))
        };
        INTERVALS.into_iter().flat_map(over)
    }

    #[test]
    fn the_first_question_of_the_running_example() {
        // The advantages of B: a1 -8, a2 +6, a3 -4; b1 -6, b2 +4, b3 +8; c1 +2, c2 -2, c3 +6.
        // On the free box every tree has three leaves, so the first tree is next, and a2 is
        // tried first. Its box is x1 > 2.5 and x2 <= 1, which reaches b1, b2, c1 and c3: the
        // sum is at least 6 - 6 + 2 > 0, and the least cell vector of the box is (1, 0).
        let model = Model::parse(RUNNING).unwrap();
        assert_eq!(branch(&model, &model.free_box()), Some(vec![1, 0]));
        // The two maximal reasons of z0 are reasons, and so is the box of the sample.
        for reason in [boxed(&[0, 0], &[0, 2]), boxed(&[0, 1], &[1, 1]), model.sample_box()] {
            assert_eq!(branch(&model, &reason), None);
        }
        // 1 < x2 <= 2 holds one point of the class B, the cell vector (2, 1).
        assert_eq!(branch(&model, &boxed(&[0, 1], &[2, 1])), Some(vec![2, 1]));
    }

    #[test]
    fn the_rule_of_ties_in_the_two_ensembles_of_the_remark() {
        // One feature, one threshold, one tree. Both leaves carry (1/2, 1/2): every point has
        // the first class, and the free box is a reason.
        let even = r#"{"id":"e","thresholds":[["1"]],"trees":[[{"f":0,"q":1,"l":1,"r":2},{"v":[1,1]},{"v":[1,1]}]],"cells":[0]}"#;
        let model = Model::parse(even).unwrap();
        assert_eq!(branch(&model, &model.free_box()), None);
        // The left leaf carries (0, 1) and the right one (1/2, 1/2): the sample, on the left,
        // has the second class, and the right cell has the first, which wins its tie.
        let mixed = r#"{"id":"m","thresholds":[["1"]],"trees":[[{"f":0,"q":1,"l":1,"r":2},{"v":[0,2]},{"v":[1,1]}]],"cells":[0]}"#;
        let model = Model::parse(mixed).unwrap();
        assert_eq!(branch(&model, &model.free_box()), Some(vec![1]));
        assert_eq!(branch(&model, &model.sample_box()), None);
    }

    #[test]
    fn the_next_tree_has_the_fewest_leaves() {
        // The first tree has three leaves, on the cells 0, 1, 2 of the first feature, with the
        // advantages -1, 0, +1 of the second class. The second tree has two, on the cells 0 and
        // 1 of the second feature, with the advantages 0 and +1. The second tree is next: its
        // right leaf is tried first, then the third leaf of the first tree, at (2, 1). With
        // the first tree next, the answer would be (2, 0).
        let text = r#"{"id":"fewest","thresholds":[["1","2"],["1"]],
            "trees":[[{"f":0,"q":1,"l":1,"r":2},{"v":[1,0]},{"f":0,"q":2,"l":3,"r":4},{"v":[1,1]},{"v":[0,1]}],
                     [{"f":1,"q":1,"l":1,"r":2},{"v":[1,1]},{"v":[0,1]}]],
            "cells":[0,0]}"#;
        let model = Model::parse(text).unwrap();
        assert_eq!(model.class, 0);
        assert_eq!(branch(&model, &model.free_box()), Some(vec![2, 1]));
        assert_eq!(answer(&mut Enumerate, &model, &model.free_box()), Some(vec![1, 1]));
    }

    #[test]
    fn the_leaves_are_tried_by_decreasing_advantage_and_then_by_index() {
        // One tree over one feature: the node 2 is the leaf of the cell 2, and the nodes 3 and
        // 4 those of the cells 0 and 1. The advantages of the second class are +1, -1, +1: the
        // leaf of the cell 2 comes before that of the cell 1, which has a greater index.
        let text = r#"{"id":"order","thresholds":[["1","2"]],
            "trees":[[{"f":0,"q":2,"l":1,"r":2},{"f":0,"q":1,"l":3,"r":4},{"v":[0,1]},{"v":[1,0]},{"v":[0,1]}]],
            "cells":[0]}"#;
        let model = Model::parse(text).unwrap();
        assert_eq!(branch(&model, &model.free_box()), Some(vec![2]));
        assert_eq!(answer(&mut Enumerate, &model, &model.free_box()), Some(vec![1]));
        // With the advantages +2, -1, +3 the leaf of the cell 1 comes first.
        let model = Model::parse(&text.replace(
            "{\"v\":[0,1]},{\"v\":[1,0]},{\"v\":[0,1]}",
            "{\"v\":[0,2]},{\"v\":[1,0]},{\"v\":[0,3]}",
        ))
        .unwrap();
        assert_eq!(branch(&model, &model.free_box()), Some(vec![1]));
    }

    #[test]
    fn the_classes_are_taken_in_their_order() {
        // One feature with two thresholds, one tree, three classes: the cell 0, of the sample,
        // has the third class, the cell 1 the second and the cell 2 the first. The first class
        // is searched first: the answer is the cell 2.
        let text = r#"{"id":"classes","thresholds":[["1","2"]],
            "trees":[[{"f":0,"q":1,"l":1,"r":2},{"v":[0,0,1]},{"f":0,"q":2,"l":3,"r":4},{"v":[0,1,0]},{"v":[1,0,0]}]],
            "cells":[0]}"#;
        let model = Model::parse(text).unwrap();
        assert_eq!(model.class, 2);
        assert_eq!(branch(&model, &model.free_box()), Some(vec![2]));
        assert_eq!(branch(&model, &boxed(&[0], &[1])), Some(vec![1]));
    }

    #[test]
    fn the_help_comes_after_the_limit_and_not_before() {
        // The first question of the running example: its search visits two states, the free box
        // and the box of a2. With a limit of two states or more the search answers. With fewer it
        // starts again with the help, and visits the same two: the help cuts no state that holds
        // a solution.
        let model = Model::parse(RUNNING).unwrap();
        for (limit, limited, states) in
            [(None, 0, 2), (Some(0), 1, 2), (Some(1), 1, 3), (Some(2), 0, 2), (Some(3), 0, 2)]
        {
            let mut oracle = Branch::with_limit(limit);
            assert_eq!(answer(&mut oracle, &model, &model.free_box()), Some(vec![1, 0]));
            assert_eq!((oracle.limited, oracle.states), (limited, states), "limit {limit:?}");
        }
        // A reason: the search of the box of the sample visits one state, which its bounds cut. The
        // second time the box is known to hold no solution.
        let mut oracle = Branch::with_limit(Some(0));
        for (limited, states) in [(1, 1), (1, 1)] {
            assert_eq!(oracle.ask(&model, &model.sample_box()), None);
            assert_eq!((oracle.limited, oracle.states), (limited, states));
        }
        let mut oracle = Branch::with_limit(Some(0)).without_facts();
        for (limited, states) in [(1, 1), (2, 2)] {
            assert_eq!(oracle.ask(&model, &model.sample_box()), None);
            assert_eq!((oracle.limited, oracle.states), (limited, states));
        }
    }

    #[test]
    fn the_limit_is_on_the_states_of_each_class() {
        // One feature with two thresholds, four trees, three classes; the sample is in the
        // middle cell, of the first class. The second class is searched first: its bounds say
        // that it may beat the first, no point agrees, and the search ends after three states
        // with nothing. The third class beats the first in the last cell: its search finds
        // that at its fourth state. Seven states in all.
        let text = r#"{"id":"three","thresholds":[["1","2"]],"trees":[
            [{"f":0,"q":1,"l":1,"r":2},{"v":[0,1,0]},{"v":[1,0,0]}],
            [{"f":0,"q":2,"l":1,"r":2},{"v":[1,0,0]},{"v":[0,1,0]}],
            [{"f":0,"q":1,"l":1,"r":2},{"v":[1,0,0]},{"f":0,"q":2,"l":3,"r":4},{"v":[1,0,0]},{"v":[0,0,1]}],
            [{"f":0,"q":2,"l":1,"r":2},{"v":[1,0,0]},{"v":[0,0,1]}]],"cells":[1]}"#;
        let model = Model::parse(text).unwrap();
        assert_eq!(model.class, 0);
        let free = model.free_box();
        // With four states for a class both searches end. With three the search of the second class
        // ends, and that of the third reaches the limit and starts again, with help: its four
        // states are visited once more. With two both reach it, and the multipliers cut the first
        // state of the second class.
        for (limit, limited, states) in [
            (None, 0, 7),
            (Some(5), 0, 7),
            (Some(4), 0, 7),
            (Some(3), 1, 3 + 3 + 4),
            (Some(2), 1, 2 + 1 + 2 + 4),
            (Some(0), 1, 1 + 4),
        ] {
            let mut oracle = Branch::with_limit(limit);
            assert_eq!(answer(&mut oracle, &model, &free), Some(vec![2]), "limit {limit:?}");
            assert_eq!((oracle.limited, oracle.states), (limited, states), "limit {limit:?}");
        }
    }

    #[test]
    fn large_integers_in_the_leaves() {
        // The leaves of the first tree hold thousands, so in the sums of the search the other
        // trees count for little, but on the cell 2 of the first feature they decide.
        let text = r#"{"id":"thousands","thresholds":[["1","2"],["1","2"]],
            "trees":[[{"f":0,"q":1,"l":1,"r":2},{"v":[3001,0]},{"f":0,"q":2,"l":3,"r":4},{"v":[0,2998]},{"v":[5,0]}],
                     [{"f":1,"q":1,"l":1,"r":2},{"v":[7,0]},{"f":1,"q":2,"l":3,"r":4},{"v":[0,2]},{"v":[0,11]}],
                     [{"f":1,"q":2,"l":1,"r":2},{"v":[3,0]},{"v":[0,3]}]],
            "cells":[0,0]}"#;
        let model = Model::parse(text).unwrap();
        assert_eq!(model.class, 0);
        let (mut reasons, mut counterexamples) = (0, 0);
        let mut oracle = Branch::with_limit(Some(0));
        for b in boxes() {
            let expected = branch(&model, &b);
            assert_eq!(answer(&mut oracle, &model, &b), expected);
            assert_eq!(answer(&mut Enumerate, &model, &b).is_some(), expected.is_some());
            reasons += usize::from(expected.is_none());
            counterexamples += usize::from(expected.is_some());
        }
        assert_eq!((reasons, counterexamples), (9, 27));
        // Some of the reasons lie in one that was asked before: they are known at once.
        assert_eq!(oracle.limited, 32);
    }

    #[test]
    fn the_multipliers_cut_what_the_two_bounds_leave_open() {
        // Twelve features with one threshold, and two trees on each: one gives a vote to the
        // second class on the left and takes one on the right, the other does the opposite. So
        // every point is a tie, which the first class wins, and the free box is a reason. The
        // bounds see two votes for the second class on each feature that is still free: the
        // search alone fixes them all, in every way. With the multipliers it ends at once.
        let trees: Vec<String> = (0..24)
            .map(|tree| {
                let (f, left, right) = (tree / 2, tree % 2, 1 - tree % 2);
                format!(
                    r#"[{{"f":{f},"q":1,"l":1,"r":2}},{{"v":[{left},{right}]}},{{"v":[{right},{left}]}}]"#
                )
            })
            .collect();
        let text = format!(
            r#"{{"id":"ties","thresholds":[{}],"trees":[{}],"cells":[{}]}}"#,
            [r#"["1"]"#; 12].join(","),
            trees.join(","),
            ["0"; 12].join(",")
        );
        let model = Model::parse(&text).unwrap();
        for (limit, limited, states) in [(None, 0, (1 << 13) - 1), (Some(0), 1, 1)] {
            let mut oracle = Branch::with_limit(limit);
            assert_eq!(oracle.ask(&model, &model.free_box()), None);
            assert_eq!((oracle.limited, oracle.states), (limited, states));
        }
    }

    #[test]
    fn the_search_by_halves_ends_where_the_multipliers_are_not_enough() {
        // Triangles: three features with one threshold, and a tree on each two of them that votes for
        // the second class if the point is on different sides of the two thresholds. No point has more
        // than two of the three votes, and the first class has two for each triangle and wins the
        // ties: the free box is a reason. The better bound sees three votes in a triangle until one of
        // its features is decided, so the search goes on until it has decided all the triangles, in
        // every way. The search by halves cuts the box at one feature of a triangle after the other.
        let triangles = 6;
        let votes = |here: usize, there: usize| {
            let leaf = |vote: usize| format!(r#"{{"v":[0,{vote}]}}"#);
            let below = format!(r#"{{"f":{there},"q":1,"l":3,"r":4}}"#);
            let above = format!(r#"{{"f":{there},"q":1,"l":5,"r":6}}"#);
            let leaves = [leaf(0), leaf(1), leaf(1), leaf(0)].join(",");
            format!(r#"[{{"f":{here},"q":1,"l":1,"r":2}},{below},{above},{leaves}]"#)
        };
        let mut trees: Vec<String> = (0..triangles)
            .flat_map(|t| {
                [(0, 1), (1, 2), (0, 2)].map(|(here, there)| votes(3 * t + here, 3 * t + there))
            })
            .collect();
        trees.push(format!(r#"[{{"v":[{},0]}}]"#, 2 * triangles));
        let text = format!(
            r#"{{"id":"triangles","thresholds":[{}],"trees":[{}],"cells":[{}]}}"#,
            vec![r#"["1"]"#; 3 * triangles].join(","),
            trees.join(","),
            vec!["0"; 3 * triangles].join(",")
        );
        let model = Model::parse(&text).unwrap();
        assert_eq!(model.class, 0);
        for (wait, states) in [(None, 50_941), (Some(10), 3_691)] {
            let mut oracle = Branch::with_limit(Some(0)).with_wait(wait);
            assert_eq!(oracle.ask(&model, &model.free_box()), None);
            assert_eq!(oracle.states, states, "{wait:?}");
        }
    }

    #[test]
    fn what_is_kept_is_of_the_model_asked() {
        // One oracle, asked about two models in turn: what is kept for the first is not used for
        // the second. The second model is the first with the classes of its leaves exchanged.
        let first = Model::parse(RUNNING).unwrap();
        let exchanged = RUNNING.replace("[9,1]", "[1,9]").replace("[2,8]", "[8,2]");
        let second = Model::parse(&exchanged.replace("[7,3]", "[3,7]")).unwrap();
        let mut oracle = Branch::with_limit(Some(0));
        let mut different = 0;
        for _ in 0..2 {
            for b in boxes() {
                let answers = [&first, &second].map(|model| {
                    let expected = Branch::with_limit(None).ask(model, &b);
                    assert_eq!(oracle.ask(model, &b), expected, "{} {b:?}", model.id);
                    expected
                });
                different += usize::from(answers[0] != answers[1]);
            }
        }
        assert!(different > 20, "{different}");
    }

    #[test]
    fn the_integers_of_the_leaves_are_not_cut_to_64_bits() {
        // The running example with every integer multiplied by 2^70: the same votes, so the
        // same answers on every box, with integers that do not fit in 64 bits.
        let narrow = Model::parse(RUNNING).unwrap();
        let mut text = RUNNING.to_string();
        for a in 1..=9i128 {
            for b in 1..=9i128 {
                let (small, large) = (format!("\"v\":[{a},{b}]"), (a << 70, b << 70));
                text = text.replace(&small, &format!("\"v\":[{},{}]", large.0, large.1));
            }
        }
        let wide = Model::parse(&text).unwrap();
        assert!(narrow.narrow && !wide.narrow);
        assert_eq!(wide.leaves[0].values, [9 << 70, 1 << 70]);
        let mut oracle = Branch::with_limit(Some(0));
        let mut counterexamples = 0;
        for b in boxes() {
            let expected = branch(&narrow, &b);
            assert_eq!(branch(&wide, &b), expected, "{b:?}");
            assert_eq!(answer(&mut oracle, &wide, &b), expected, "{b:?}");
            counterexamples += usize::from(expected.is_some());
        }
        assert_eq!(counterexamples, 28);
        // For the other questions what is known is enough.
        assert_eq!(oracle.limited, 32);

        // One feature, one threshold, one tree, two classes. On the left the first class has
        // 2^64 + 1 and the second 2; on the right 1 and 2^64. Cut to 64 bits these are 1 and 2,
        // 1 and 0: the classes of the two cells would be exchanged.
        let cut = r#"{"id":"cut","thresholds":[["1"]],"trees":[[{"f":0,"q":1,"l":1,"r":2},
            {"v":[18446744073709551617,2]},{"v":[1,18446744073709551616]}]],"cells":[0]}"#;
        // Then with a second tree whose leaves differ by one, which 2^64 does not hide.
        let two = cut.replace(
            "]],\"cells\"",
            "],[{\"f\":0,\"q\":1,\"l\":1,\"r\":2},{\"v\":[1,0]},{\"v\":[0,0]}]],\"cells\"",
        );
        for (text, trees) in [(cut, 1), (two.as_str(), 2)] {
            let model = Model::parse(text).unwrap();
            assert_eq!((model.trees.len(), model.narrow), (trees, false));
            assert_eq!((model.class, model.vote(&model.reach(&[1]))), (0, 1));
            assert_eq!(branch(&model, &model.sample_box()), None);
            for b in [boxed(&[1], &[1]), model.free_box()] {
                assert_eq!(branch(&model, &b), Some(vec![1]));
                assert_eq!(answer(&mut Enumerate, &model, &b), Some(vec![1]));
            }
        }
    }

    #[test]
    fn no_tree_and_one_class() {
        let empty =
            Model::parse(r#"{"id":"empty","thresholds":[[]],"trees":[],"cells":[0]}"#).unwrap();
        assert_eq!(branch(&empty, &empty.free_box()), None);
        let one = r#"{"id":"one","thresholds":[["1"]],"trees":[[{"f":0,"q":1,"l":1,"r":2},{"v":[1]},{"v":[2]}]],"cells":[0]}"#;
        let one = Model::parse(one).unwrap();
        assert_eq!(branch(&one, &one.free_box()), None);
    }
}
