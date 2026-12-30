//! The search by halves, the last help of a long search: whether a state holds a solution, looked
//! for in an order of its own (`docs/SPEC.md`, section 5.5).
//!
//! The search of a class takes the leaves of one tree after the other, and its answer depends on
//! this order. On a few boxes it goes through millions of states with no solution, which the better
//! bound cuts one by one. The search by halves cuts the box of a state in two at a threshold,
//! where this lowers the bound the most, and takes away from the box what the bound says to hold no
//! solution. A few hundred boxes are then enough to know that the state holds none, or to find
//! one. A solution found here is not the answer: the search of the class goes on, and knows that
//! there is one.

use super::{Bound, Search, State};
use crate::multipliers::{Cut, Multipliers};
use crate::oracle::Integer;

/// A box has another pass as long as the last one has taken from the bound more than one part in
/// this many of what is still over the need of the class.
const RATE: i64 = 30;

/// The search by halves does not know: it has made all its passes, or it has come to a box that is
/// open only because the integers of the multipliers are rounded.
#[derive(Debug)]
pub(super) struct Silent;

/// What the bound leaves of a state.
enum Squeezed {
    /// Nothing: it holds no solution.
    Empty,
    /// One of its solutions.
    Solved(Vec<usize>),
    /// A box whose bound is over the need of the class, by this much.
    Open(i64),
}

/// A side of a cut that is still open, and how much its bound is over the need of the class.
struct Side<T> {
    state: State<T>,
    over: i64,
}

impl<T: Integer> Search<T> {
    /// A solution of a state, if it holds one. `passes` is the number of the passes that may still be
    /// made to know it.
    pub(super) fn halves(
        &self,
        state: &State<T>,
        multipliers: &mut Multipliers,
        passes: &mut u64,
    ) -> Result<Option<Vec<usize>>, Silent> {
        let mut state = state.clone();
        'state: loop {
            let over = match self.squeeze(&mut state, multipliers, passes)? {
                Squeezed::Empty => return Ok(None),
                Squeezed::Solved(cells) => return Ok(Some(cells)),
                Squeezed::Open(over) => over,
            };
            // Every cut is tried. If one side holds no solution, the other is all that is left of the
            // state.
            let kept = multipliers.kept();
            let mut best: Option<(i128, [Side<T>; 2])> = None;
            for cut in multipliers.cuts() {
                let mut open = Vec::new();
                for mut state in self.sides(&state, &cut) {
                    multipliers.start_from(&kept);
                    match self.squeeze(&mut state, multipliers, passes)? {
                        Squeezed::Empty => {}
                        Squeezed::Solved(cells) => return Ok(Some(cells)),
                        Squeezed::Open(over) => open.push(Side { state, over }),
                    }
                }
                let Some(above) = open.pop() else {
                    return Ok(None);
                };
                let Some(below) = open.pop() else {
                    state = above.state;
                    continue 'state;
                };
                let gain = |side: &Side<T>| i128::from((over - side.over).max(0)) + 1;
                let gains = gain(&below) * gain(&above);
                if best.as_ref().is_none_or(|(most, _)| gains > *most) {
                    best = Some((gains, [below, above]));
                }
            }
            // Both sides are open at every cut. The search goes on with the cut that takes most from the
            // two bounds, and from the side whose bound is larger.
            let (_, [below, above]) = best.ok_or(Silent)?;
            let (first, second) =
                if above.over > below.over { (above, below) } else { (below, above) };
            multipliers.start_from(&kept);
            if let Some(cells) = self.halves(&first.state, multipliers, passes)? {
                return Ok(Some(cells));
            }
            multipliers.start_from(&kept);
            state = second.state;
        }
    }

    /// Takes away from the box of a state what its bound says to hold no solution, again and again as
    /// long as some tree loses a leaf by it.
    fn squeeze(
        &self,
        state: &mut State<T>,
        multipliers: &mut Multipliers,
        passes: &mut u64,
    ) -> Result<Squeezed, Silent> {
        let mut inside = state.clone();
        loop {
            match self.bound(state) {
                Bound::Cut => return Ok(Squeezed::Empty),
                Bound::Beaten => return Ok(Squeezed::Solved(self.cells(state).lo)),
                Bound::Open => {}
            }
            let b = self.cells(state);
            let made = multipliers.passes;
            let over = multipliers.over(&b, self.all.len(), self.leaves(state), RATE);
            *passes = passes.checked_sub(multipliers.passes - made).ok_or(Silent)?;
            if over < 0 {
                return Ok(Squeezed::Empty);
            }
            let Some((b, cells)) = multipliers.narrow(over) else {
                return Ok(Squeezed::Empty);
            };
            self.shrink(state, self.frame.ends(&b.lo, &b.hi).enumerate(), &mut inside);
            std::mem::swap(state, &mut inside);
            if state.reached == inside.reached {
                let solved = self.is_solution(&cells);
                return Ok(if solved { Squeezed::Solved(cells) } else { Squeezed::Open(over) });
            }
        }
    }

    /// The two sides of a cut of the box of a state: the one below the threshold and the one above.
    fn sides(&self, state: &State<T>, cut: &Cut) -> [State<T>; 2] {
        let (mut below, mut above) = (self.cells(state), self.cells(state));
        below.hi[cut.feature] = cut.cell - 1;
        above.lo[cut.feature] = cut.cell;
        [below, above].map(|b| {
            let mut side = state.clone();
            self.shrink(state, self.frame.ends(&b.lo, &b.hi).enumerate(), &mut side);
            side
        })
    }

    /// Whether the class beats that of the sample at a point.
    fn is_solution(&self, cells: &[usize]) -> bool {
        let advantage = |leaf: usize| {
            let values = &self.model.leaves[leaf].values;
            T::of(values[self.class] - values[self.model.class])
        };
        let leaves = self.model.reach(cells).into_iter();
        self.beats(leaves.map(advantage).fold(T::ZERO, |sum, advantage| sum + advantage))
    }
}
