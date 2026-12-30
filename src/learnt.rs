//! What the searches for a class have learnt, kept from one question to the next: boxes that hold
//! no solution, and boxes all of whose points are solutions.
//!
//! The questions of a run are about boxes that lie in one another, so the same facts are needed
//! again and again. A box that lies in one that holds no solution holds none; a box that meets one
//! whose points are all solutions holds one. Both are true whatever is kept and whatever is
//! forgotten, and the answer of the oracle is a function of the box alone: these facts spare work,
//! and change no answer.
//!
//! A box is a row of numbers, its ends: for each feature its first cell, and the number of the
//! cells after its last one. The larger the numbers, the smaller the box: a box lies in another
//! exactly when none of its ends is below that of the other.

use crate::model::Model;

/// Rows of numbers, to be asked whether one of them has no number above that of a given row.
///
/// A row is on watch at one of its numbers that are not zero: as long as the rows that are given
/// have less there, it is not looked at. When a given row has as much, the row on watch is read; if
/// another of its numbers is above that of the given row, it goes on watch there. The rows that are
/// given one after the other are much alike, so most of the rows stay where they are.
struct Rows {
    /// For each column, the place of its watches; the watch at the number `v` of a column is `v`
    /// places after.
    first: Vec<usize>,
    /// For each watch, the rows that are there; and the watches with some, as bits.
    watches: Vec<Vec<u32>>,
    filled: Vec<u64>,
    /// The rows by their number, and the numbers that no row has.
    rows: Vec<Row>,
    free: Vec<u32>,
    len: usize,
    /// Whether there is a row of zeros alone, which has no number above any.
    zeros: bool,
    /// The most rows, and the number of them at which those with nothing to say are looked for.
    most: usize,
    full: usize,
    now: u64,
    /// The rows that have been read, over all the questions; those read when the last look for the
    /// rows with nothing to say has ended; and the row where the next one begins.
    read: u64,
    cleaned: u64,
    from: usize,
}

/// A row: its columns with a number that is not zero, those with the largest share of the numbers
/// of the column first; its watch; and when it was last the answer.
struct Row {
    numbers: Vec<(u16, u16)>,
    watch: usize,
    used: u64,
}

/// A question that has read as many rows as it may, and has no answer yet.
struct Unfinished;

impl Rows {
    /// The number of rows from which those with nothing to say are looked for.
    const FULL: usize = 1 << 10;

    /// No rows, with numbers up to `last` in each column. With more than `most` rows the ones that
    /// have not been used for the longest time are forgotten.
    fn new(last: &[u16], most: usize) -> Rows {
        assert!(last.len() < usize::from(u16::MAX) && most >= Rows::FULL);
        let mut first = Vec::new();
        let mut places = 0;
        for &last in last {
            first.push(places);
            places += usize::from(last) + 1;
        }
        Rows {
            first,
            watches: vec![Vec::new(); places],
            filled: vec![0; places.div_ceil(64)],
            rows: Vec::new(),
            free: Vec::new(),
            len: 0,
            zeros: false,
            most,
            full: Rows::FULL,
            now: 0,
            read: 0,
            cleaned: 0,
            from: 0,
        }
    }

    fn watch(&mut self, number: u32, watch: usize) {
        self.rows[number as usize].watch = watch;
        self.watches[watch].push(number);
        self.filled[watch / 64] |= 1 << (watch % 64);
    }

    /// The first watch with rows from a place on, and before another.
    fn next(&self, from: usize, to: usize) -> Option<usize> {
        let mut at = from / 64;
        let mut word = self.filled[at] & (!0 << (from % 64));
        loop {
            if word != 0 {
                let watch = 64 * at + word.trailing_zeros() as usize;
                return (watch < to).then_some(watch);
            }
            at += 1;
            if 64 * at >= to {
                return None;
            }
            word = self.filled[at];
        }
    }

    /// A row with no number above that of `row`, if at most `limit` rows have to be read. It can
    /// stop at any row: each one is always on watch at one of its numbers.
    fn at_most(&mut self, row: &[u16], limit: u64) -> Result<Option<u32>, Unfinished> {
        let stop = self.read.saturating_add(limit);
        for (column, &number) in row.iter().enumerate().filter(|&(_, &number)| number > 0) {
            let first = self.first[column];
            let to = first + usize::from(number) + 1;
            let mut from = first + 1;
            while let Some(watch) = self.next(from, to) {
                while let Some(&kept) = self.watches[watch].last() {
                    if self.read == stop {
                        return Err(Unfinished);
                    }
                    self.read += 1;
                    let above =
                        |&&(column, number): &&(u16, u16)| number > row[usize::from(column)];
                    let Some(&(column, number)) =
                        self.rows[kept as usize].numbers.iter().find(above)
                    else {
                        return Ok(Some(kept));
                    };
                    self.watches[watch].pop();
                    self.watch(kept, self.first[usize::from(column)] + usize::from(number));
                }
                self.filled[watch / 64] &= !(1 << (watch % 64));
                from = watch + 1;
                if from >= to {
                    break;
                }
            }
        }
        Ok(None)
    }

    /// Whether there is a row with no number above that of `row`, if at most `limit` rows have to
    /// be read.
    fn any_within(&mut self, row: &[u16], limit: u64) -> Result<bool, Unfinished> {
        self.now += 1;
        if self.zeros {
            return Ok(true);
        }
        let found = self.at_most(row, limit)?;
        if let Some(number) = found {
            self.rows[number as usize].used = self.now;
        }
        Ok(found.is_some())
    }

    /// Whether there is a row with no number above that of `row`.
    fn any_at_most(&mut self, row: &[u16]) -> bool {
        matches!(self.any_within(row, u64::MAX), Ok(true))
    }

    fn push(&mut self, row: &[u16], last: &[u16]) {
        let numbers = row.iter().enumerate().filter(|&(_, &number)| number > 0);
        let mut numbers: Vec<(u16, u16)> = numbers.map(|(c, &number)| (c as u16, number)).collect();
        // by decreasing share of the last number of the column, and then by column
        let share = |&(c, number): &(u16, u16)| {
            (std::cmp::Reverse((u32::from(number) << 16) / u32::from(last[usize::from(c)])), c)
        };
        numbers.sort_by_key(share);
        let Some(&(column, number)) = numbers.first() else {
            self.zeros = true;
            return;
        };
        let watch = self.first[usize::from(column)] + usize::from(number);
        let new = Row { numbers, watch, used: self.now };
        let place = self.free.pop().unwrap_or(self.rows.len() as u32);
        if place as usize == self.rows.len() {
            self.rows.push(new);
        } else {
            self.rows[place as usize] = new;
        }
        self.watch(place, watch);
        self.len += 1;
    }

    fn numbers(&self) -> Vec<u32> {
        (0..self.rows.len() as u32)
            .filter(|&at| !self.rows[at as usize].numbers.is_empty())
            .collect()
    }

    fn unwatch(&mut self, number: u32) {
        let watch = self.rows[number as usize].watch;
        let place = self.watches[watch].iter().position(|&other| other == number);
        self.watches[watch].swap_remove(place.expect("a row on watch"));
        if self.watches[watch].is_empty() {
            self.filled[watch / 64] &= !(1 << (watch % 64));
        }
    }

    fn forget(&mut self, number: u32) {
        self.unwatch(number);
        self.rows[number as usize].numbers = Vec::new();
        self.free.push(number);
        self.len -= 1;
    }

    /// Takes away rows that say nothing more than another one, which has no number above theirs.
    /// It looks at them one after the other, from where it has stopped the last time, and stops when
    /// it has read more than `limit` rows.
    fn clean(&mut self, limit: u64) {
        let mut row = vec![0; self.first.len()];
        let numbers = self.numbers();
        let start = self.read;
        let first = numbers.partition_point(|&number| (number as usize) < self.from);
        self.from = 0;
        for &number in numbers[first..].iter().chain(&numbers[..first]) {
            if self.read - start > limit {
                self.from = number as usize;
                break;
            }
            row.fill(0);
            for &(column, number) in &self.rows[number as usize].numbers {
                row[usize::from(column)] = number;
            }
            // the row itself is taken away from its watch while the others are asked
            self.unwatch(number);
            let other = matches!(self.at_most(&row, u64::MAX), Ok(Some(_)));
            let watch = self.rows[number as usize].watch;
            self.watch(number, watch);
            if other {
                self.forget(number);
            }
        }
        self.cleaned = self.read;
    }

    /// Takes away the rows that have not been used for the longest time, down to half of the most.
    fn age(&mut self) {
        let mut numbers = self.numbers();
        numbers.sort_by_key(|&number| std::cmp::Reverse((self.rows[number as usize].used, number)));
        for number in numbers.split_off(self.most / 2) {
            self.forget(number);
        }
    }
}

/// The features of a model that have a threshold, those with more thresholds first, and the last cell
/// of each: the order of the ends of its boxes.
pub struct Frame(pub Vec<(usize, u16)>);

impl Frame {
    pub fn new(model: &Model) -> Frame {
        let mut features: Vec<(usize, u16)> = Vec::new();
        for (f, &last) in model.thresholds.iter().enumerate().filter(|&(_, &last)| last > 0) {
            features.push((f, u16::try_from(last).expect("fewer than 2^16 thresholds")));
        }
        assert!(features.iter().all(|&(_, last)| last < u16::MAX));
        features.sort_by_key(|&(f, last)| (std::cmp::Reverse(last), f));
        Frame(features)
    }

    /// The ends of a box.
    pub fn ends<'a>(&'a self, lo: &'a [usize], hi: &'a [usize]) -> impl Iterator<Item = u16> + 'a {
        self.0.iter().flat_map(|&(f, last)| [lo[f] as u16, last - hi[f] as u16])
    }
}

/// Boxes, to be asked whether one of them meets a box.
///
/// The rows answer most of the questions with a few of them read. Now and then the boxes that are
/// asked one after the other are not alike, and many rows have to be read for each. So a question
/// may read only some; if they are not enough, all the boxes are asked together, by columns.
pub struct Regions {
    /// The last cell of the feature of each end.
    last: Vec<u16>,
    rows: Rows,
    row: Vec<u16>,
    /// The boxes by columns, from the first question that the rows do not answer.
    columns: Option<Columns>,
    /// The rows that the next question may read: half as many as the last one if they were not
    /// enough, and twice as many if they were, from `least` to `most`. If boxes may be forgotten
    /// there is no limit, and no columns.
    patience: u64,
    least: u64,
    most: u64,
}

impl Regions {
    const LEAST: u64 = 1 << 4;
    const MOST: u64 = 1 << 12;

    /// No boxes; when there are `most`, a new one takes the place of another.
    pub fn new(frame: &Frame, most: usize) -> Regions {
        let last: Vec<u16> = frame.0.iter().flat_map(|&(_, last)| [last, last]).collect();
        let (rows, row) = (Rows::new(&last, most), vec![0; last.len()]);
        let (patience, least, most) = (u64::MAX, u64::MAX, u64::MAX);
        Regions { last, rows, row, columns: None, patience, least, most }
    }

    /// No boxes, and none is ever forgotten.
    pub fn all(frame: &Frame) -> Regions {
        let (least, most) = (Regions::LEAST, Regions::MOST);
        Regions { patience: most, least, most, ..Regions::new(frame, usize::MAX) }
    }

    /// Whether one of the boxes meets the box with these ends: on each feature its first cell is
    /// not after the last cell of the other, and its last cell not before the first.
    pub fn any_meets(&mut self, ends: &[u16]) -> bool {
        for end in 0..ends.len() {
            self.row[end] = self.last[end] - ends[end ^ 1];
        }
        if let Ok(said) = self.rows.any_within(&self.row, self.patience) {
            self.patience = self.patience.saturating_mul(2).min(self.most);
            return said;
        }
        self.patience = (self.patience / 2).max(self.least);
        if self.columns.is_none() {
            self.columns = Some(Columns::new(self));
        }
        self.columns.as_mut().expect("just made").any_meets(ends)
    }

    pub fn push(&mut self, ends: &[u16]) {
        self.rows.push(ends, &self.last);
        if let Some(columns) = &mut self.columns {
            columns.push(ends);
        }
        if self.rows.len > self.rows.most {
            self.rows.age();
        }
    }
}

/// Some boxes, to be asked about the extensions of boxes that meet none of them.
///
/// Such a box misses each of them on some feature. Its extension by one cell, at one end, meets
/// those that it misses at that end alone and that have the cell. So one passage over the boxes,
/// with a bit for each, answers for all the extensions.
pub struct Columns {
    last: Vec<u16>,
    len: usize,
    /// For each end, the number of each box there; and, for a number, the boxes with at least as
    /// much there and how many they are, once they are needed.
    numbers: Vec<Vec<u16>>,
    at_least: Vec<Vec<Option<Vec<u64>>>>,
    many: Vec<Vec<usize>>,
    /// Of the box in question: the boxes that it misses, and those that it misses at two ends.
    missed: Vec<u64>,
    twice: Vec<u64>,
    /// The part where a box was met the last time.
    met: usize,
}

impl Columns {
    /// The words of a part of the boxes.
    const PART: usize = 64;

    /// The boxes of `regions`.
    pub fn new(regions: &Regions) -> Columns {
        let rows = &regions.rows;
        assert!(rows.free.is_empty() && !rows.zeros);
        let mut numbers = vec![vec![0; rows.len]; regions.last.len()];
        for (place, row) in rows.rows.iter().enumerate() {
            for &(end, number) in &row.numbers {
                numbers[usize::from(end)][place] = number;
            }
        }
        let words = rows.len.div_ceil(64);
        let none = |&last: &u16| vec![None; usize::from(last) + 2];
        Columns {
            last: regions.last.clone(),
            len: rows.len,
            numbers,
            at_least: regions.last.iter().map(none).collect(),
            many: regions.last.iter().map(|&last| vec![0; usize::from(last) + 2]).collect(),
            missed: vec![0; words],
            twice: vec![0; words],
            met: 0,
        }
    }

    pub fn push(&mut self, ends: &[u16]) {
        let (word, bit) = (self.len / 64, self.len % 64);
        self.len += 1;
        self.missed.resize(word + 1, 0);
        self.twice.resize(word + 1, 0);
        for (end, &number) in ends.iter().enumerate() {
            self.numbers[end].push(number);
            for (least, boxes) in self.at_least[end].iter_mut().enumerate() {
                if let Some(boxes) = boxes {
                    let one = usize::from(number) >= least;
                    boxes.resize(word + 1, 0);
                    boxes[word] |= u64::from(one) << bit;
                    self.many[end][least] += usize::from(one);
                }
            }
        }
    }

    fn need(&mut self, end: usize, least: usize) {
        if self.at_least[end][least].is_none() {
            let bit = |(at, &number): (usize, &u16)| u64::from(usize::from(number) >= least) << at;
            let word = |part: &[u16]| part.iter().enumerate().map(bit).fold(0, |a, b| a | b);
            let boxes: Vec<u64> = self.numbers[end].chunks(64).map(word).collect();
            self.many[end][least] = boxes.iter().map(|word| word.count_ones() as usize).sum();
            self.at_least[end][least] = Some(boxes);
        }
    }

    /// Whether one of the boxes meets a box. The boxes are looked at in parts, from the part where a
    /// box was met the last time; and in a part, end by end, until all its boxes are missed. The
    /// ends at which the most boxes are missed come first.
    pub fn any_meets(&mut self, ends: &[u16]) -> bool {
        // The box misses those that end before its first cell, and those that begin after its last.
        let mut sides = Vec::new();
        for end in (0..ends.len()).filter(|&end| ends[end] > 0) {
            let least = usize::from(self.last[end] - ends[end]) + 1;
            self.need(end ^ 1, least);
            sides.push((end ^ 1, least));
        }
        sides.sort_by_key(|&(end, least)| std::cmp::Reverse(self.many[end][least]));
        let column = |&(end, least): &(usize, usize)| -> &[u64] {
            self.at_least[end][least].as_deref().expect("just made")
        };
        let columns: Vec<&[u64]> = sides.iter().map(column).collect();
        let words = self.len.div_ceil(64);
        let meets = |part: usize| {
            let from = part * Columns::PART;
            let to = (from + Columns::PART).min(words);
            let mut missed = [0; Columns::PART];
            if to == words && !self.len.is_multiple_of(64) {
                // there is no box in the last places
                missed[to - from - 1] = !0 << (self.len % 64);
            }
            !columns.iter().any(|column| {
                let mut all = !0;
                for (missed, word) in missed.iter_mut().zip(&column[from..to]) {
                    *missed |= word;
                    all &= *missed;
                }
                all == !0
            })
        };
        let parts = words.div_ceil(Columns::PART);
        let first = self.met.min(parts.saturating_sub(1));
        let found = (first..parts).chain(0..first).find(|&part| meets(part));
        if let Some(part) = found {
            self.met = part;
        }
        found.is_some()
    }

    /// For each end of a box where it can be extended by one cell, whether the extension meets one
    /// of the boxes; `None` if the box itself meets one.
    pub fn extensions(&mut self, ends: &[u16]) -> Option<Vec<bool>> {
        // At its first cell the box misses those that end before it, and at its last cell those
        // that begin after it: with one cell more it misses those that are further by one.
        let some: Vec<usize> = (0..ends.len()).filter(|&end| ends[end] > 0).collect();
        let least = |last: &[u16], end: usize| usize::from(last[end] - ends[end]) + 1;
        for &end in &some {
            let least = least(&self.last, end);
            self.need(end ^ 1, least);
            self.need(end ^ 1, least + 1);
        }
        let boxes = |end: usize| {
            let (least, columns) = (least(&self.last, end), &self.at_least[end ^ 1]);
            let column = |at: usize| columns[at].as_deref().expect("just made");
            (column(least), column(least + 1))
        };
        self.missed.fill(0);
        self.twice.fill(0);
        for &end in &some {
            let words = self.missed.iter_mut().zip(&mut self.twice).zip(boxes(end).0);
            for ((missed, twice), word) in words {
                *twice |= *missed & word;
                *missed |= word;
            }
        }
        let missed: usize = self.missed.iter().map(|word| word.count_ones() as usize).sum();
        if missed < self.len {
            return None;
        }
        let mut met = vec![false; ends.len()];
        for &end in &some {
            let (near, further) = boxes(end);
            let mut words = near.iter().zip(further).zip(&self.twice);
            met[end] = words.any(|((near, further), twice)| near & !further & !twice != 0);
        }
        Some(met)
    }
}

/// The facts about the boxes of one class.
pub struct Learnt {
    /// Whether facts are kept. If not, nothing is ever known of a box.
    on: bool,
    last: Vec<u16>,
    empty: Rows,
    solved: Regions,
}

impl Learnt {
    /// The most boxes of each kind that are kept.
    pub const MOST: usize = 1 << 17;

    /// No facts, and room for about `most` of each kind; with none, no fact is ever kept.
    pub fn new(frame: &Frame, most: usize) -> Learnt {
        let solved = Regions::new(frame, most.max(Rows::FULL));
        let empty = Rows::new(&solved.last, most.max(Rows::FULL));
        Learnt { on: most > 0, last: solved.last.clone(), empty, solved }
    }

    /// Whether the box lies in one that is known to hold no solution.
    pub fn holds_none(&mut self, ends: &[u16]) -> bool {
        self.on && self.empty.any_at_most(ends)
    }

    /// Whether the box meets one that is known to hold solutions only.
    pub fn holds_one(&mut self, ends: &[u16]) -> bool {
        self.on && self.solved.any_meets(ends)
    }

    /// The box holds no solution. The boxes that lie in it have nothing more to say: they are looked
    /// for each time that the boxes are twice as many as those left the last time, with as much work
    /// as the questions since then have taken.
    pub fn none_in(&mut self, ends: &[u16]) {
        if !self.on {
            return;
        }
        self.empty.push(ends, &self.last);
        if self.empty.len > self.empty.full {
            self.empty.clean(self.empty.read - self.empty.cleaned);
            if self.empty.len > self.empty.most {
                self.empty.age();
            }
            self.empty.full = (2 * self.empty.len).max(Rows::FULL);
        }
    }

    /// All the points of the box are solutions.
    pub fn all_in(&mut self, ends: &[u16]) {
        if self.on {
            self.solved.push(ends);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Columns, Frame, Learnt, Regions, Rows};

    fn draws() -> impl FnMut(usize) -> usize {
        let mut word = 0x9e37_79b9_7f4a_7c15_u64;
        move |n| {
            word ^= word << 13;
            word ^= word >> 7;
            word ^= word << 17;
            (word >> 33) as usize % n
        }
    }

    fn below(a: &[u16], b: &[u16]) -> bool {
        a.iter().zip(b).all(|(a, b)| a <= b)
    }

    /// The rows are those of a list, whatever goes in and out.
    #[test]
    fn rows_are_a_list() {
        let mut draw = draws();
        for width in [1, 2, 3, 5, 8, 40] {
            let last = vec![70u16; width];
            let (mut rows, mut list) = (Rows::new(&last, 1 << 20), Vec::<Vec<u16>>::new());
            let (mut found, mut cleaned) = (0, 0);
            for step in 0..3_000 {
                // most of the numbers of a wide row are zero
                let largest = [71, 9, 3][step % 3];
                let mut number = || if draw(width) < 6 { draw(largest) as u16 } else { 0 };
                let row: Vec<u16> = (0..width).map(|_| number()).collect();
                let expected = list.iter().any(|other| below(other, &row));
                assert_eq!(rows.any_at_most(&row), expected, "{row:?}");
                found += usize::from(expected);
                if step % 500 == 249 {
                    // it stops, and goes on from there the next time
                    rows.clean(20);
                }
                if step % 500 == 499 {
                    let before = rows.len;
                    rows.clean(u64::MAX);
                    cleaned += before - rows.len;
                    // what is left says the same, and no row says more than another
                    let kept: Vec<Vec<u16>> = rows
                        .numbers()
                        .iter()
                        .map(|&at| {
                            let mut row = vec![0; width];
                            for &(c, number) in &rows.rows[at as usize].numbers {
                                row[usize::from(c)] = number;
                            }
                            row
                        })
                        .collect();
                    assert_eq!(kept.len(), rows.len);
                    for (i, a) in kept.iter().enumerate() {
                        assert!(kept.iter().enumerate().all(|(j, b)| i == j || !below(b, a)));
                    }
                    let said = |row: &Vec<u16>| rows.zeros || kept.iter().any(|a| below(a, row));
                    assert!(list.iter().all(said));
                }
                if step % 3 != 2 || row.iter().any(|&number| number > 0) && step % 7 == 0 {
                    rows.push(&row, &last);
                    list.push(row);
                }
            }
            assert!(found > 0 && cleaned > 0, "{width} {found} {cleaned}");
        }
    }

    /// When there is no more room half of the rows stay: those that have been the answer, or have
    /// come in, last.
    #[test]
    fn the_rows_used_last_stay() {
        let last = [3_000u16, 3_000];
        // a row has no number above those of another one only if they are the same
        let row = |k: usize| [k as u16, 3_000 - k as u16];
        let mut rows = Rows::new(&last, Rows::FULL);
        let (old, new) = (Rows::FULL - 100, Rows::FULL);
        (0..old).for_each(|k| rows.push(&row(k), &last));
        let used = |k: &usize| k.is_multiple_of(3);
        assert!((0..old).filter(used).all(|k| rows.any_at_most(&row(k))));
        (old..new).for_each(|k| rows.push(&row(k), &last));
        rows.age();
        assert_eq!(rows.len, Rows::FULL / 2);
        assert!((0..old).filter(used).chain(old..new).all(|k| rows.any_at_most(&row(k))));
        let left = (0..new).filter(|&k| rows.any_at_most(&row(k))).count();
        assert_eq!(left, Rows::FULL / 2);
    }

    /// Against the points, on boxes over three features; and when there is no more room what is
    /// said is still true.
    #[test]
    fn what_is_known_of_a_box() {
        let mut draw = draws();
        let last = [9u16, 8, 7];
        for most in [1 << 10, 1 << 20] {
            // the points of a box that are solutions: those whose cells add up to a multiple of three
            let frame = Frame(last.iter().copied().enumerate().collect());
            let mut learnt = Learnt::new(&frame, most);
            let (mut empty, mut solved) = (Vec::<Vec<u16>>::new(), Vec::<Vec<u16>>::new());
            let mut answers = [0; 4];
            for _ in 0..20_000 {
                let mut ends = Vec::new();
                let mut cells = Vec::new();
                for &last in &last {
                    let a = draw(last as usize + 1) as u16;
                    let b = (a + draw(3) as u16).min(last);
                    ends.extend([a, last - b]);
                    cells.push(a..=b);
                }
                let points = |solution: bool| {
                    let mut count = 0;
                    for x in cells[0].clone() {
                        for y in cells[1].clone() {
                            for z in cells[2].clone() {
                                count += usize::from(((x + y + z) % 3 == 0) == solution);
                            }
                        }
                    }
                    count
                };
                let (one, none) = (learnt.holds_one(&ends), learnt.holds_none(&ends));
                assert!(!(one && none));
                assert!(!one || points(true) > 0);
                assert!(!none || points(true) == 0);
                if most == 1 << 20 {
                    // nothing has been forgotten
                    assert_eq!(none, empty.iter().any(|a| below(a, &ends)));
                    let meets = |a: &Vec<u16>| {
                        (0..3).all(|f| {
                            a[2 * f] <= last[f] - ends[2 * f + 1]
                                && ends[2 * f] <= last[f] - a[2 * f + 1]
                        })
                    };
                    assert_eq!(one, solved.iter().any(meets));
                }
                answers[usize::from(one) + 2 * usize::from(none)] += 1;
                if points(true) == 0 && !none {
                    learnt.none_in(&ends);
                    empty.push(ends);
                } else if points(false) == 0 && !one {
                    learnt.all_in(&ends);
                    solved.push(ends);
                }
            }
            assert!(answers[1] > 0 && answers[2] > 0 && answers[3] == 0, "{answers:?}");
        }
    }

    /// The boxes asked by rows, by columns, and by the ones and then by the others, against the
    /// boxes one by one; and the rows stay in order when a question leaves them half way.
    #[test]
    fn boxes_by_rows_and_by_columns() {
        let mut draw = draws();
        let mut answers = [0; 2];
        for (features, boxes) in [(1, 5), (2, 40), (4, 700), (9, 5_000)] {
            let frame = Frame((0..features).map(|f| (f, 12 - f as u16)).collect());
            let last: Vec<u16> = frame.0.iter().flat_map(|&(_, last)| [last, last]).collect();
            let mut ends = |wide: usize| -> Vec<u16> {
                let one = |&(_, last): &(usize, u16)| {
                    let a = draw(last as usize + 1) as u16;
                    [a, last - (a + draw(wide) as u16).min(last)]
                };
                frame.0.iter().flat_map(one).collect()
            };
            // a question may read no row, a few, or all of them
            let mut ways = [(0, 0), (1, 8), (40, 40), (u64::MAX, u64::MAX)].map(|(least, most)| {
                Regions { patience: most, least, most, ..Regions::all(&frame) }
            });
            let mut list: Vec<Vec<u16>> = Vec::new();
            for step in 0..3 * boxes {
                let b = ends([2, 5, 13][step % 3]);
                let meets = |a: &Vec<u16>| {
                    (0..b.len()).step_by(2).all(|low| {
                        a[low] <= last[low] - b[low + 1] && b[low] <= last[low] - a[low + 1]
                    })
                };
                let expected = list.iter().any(meets);
                for way in &mut ways {
                    assert_eq!(way.any_meets(&b), expected, "{b:?} {} {}", way.least, way.most);
                }
                answers[usize::from(expected)] += 1;
                if step % 3 == 0 {
                    let new = ends(if features < 4 { 2 } else { 6 });
                    if new.iter().any(|&number| number > 0) {
                        ways.iter_mut().for_each(|way| way.push(&new));
                        list.push(new);
                    }
                }
            }
            assert!(ways[0].columns.is_some() && ways[3].columns.is_none());
            assert!(ways[..2].iter().all(|way| way.rows.len == list.len()));
        }
        assert!(answers[0] > 500 && answers[1] > 500, "{answers:?}");
    }

    /// The extensions of boxes, against the boxes one by one.
    #[test]
    fn the_extensions_of_a_box() {
        let mut draw = draws();
        let (mut inside, mut answers) = (0, [0; 2]);
        for (features, count) in [(1, 3), (2, 10), (3, 70), (6, 300)] {
            let frame = Frame((0..features).map(|f| (f, 9 - f as u16)).collect());
            let last: Vec<u16> = frame.0.iter().flat_map(|&(_, last)| [last, last]).collect();
            let mut ends = |wide: usize| -> Vec<u16> {
                let one = |&(_, last): &(usize, u16)| {
                    let a = draw(last as usize + 1) as u16;
                    [a, last - (a + draw(wide) as u16).min(last)]
                };
                frame.0.iter().flat_map(one).collect()
            };
            let mut regions = Regions::all(&frame);
            (0..count / 2).for_each(|_| regions.push(&ends(3)));
            let mut columns = Columns::new(&regions);
            for step in 0..2_000 {
                if step % 10 == 0 && step / 10 < count / 2 {
                    let new = ends(3);
                    regions.push(&new);
                    columns.push(&new);
                }
                let b = ends(5);
                let met = columns.extensions(&b);
                assert_eq!(met.is_none(), regions.any_meets(&b));
                let Some(met) = met else {
                    inside += 1;
                    continue;
                };
                for end in 0..b.len() {
                    // the cell that the extension adds, alone on its feature
                    let expected = b[end] > 0 && {
                        let mut added = b.clone();
                        added[end] -= 1;
                        added[end ^ 1] = last[end] - added[end];
                        regions.any_meets(&added)
                    };
                    assert_eq!(met[end], expected, "{b:?} {end}");
                    answers[usize::from(expected)] += 1;
                }
            }
        }
        assert!(inside > 100 && answers[0] > 1_000 && answers[1] > 1_000, "{inside} {answers:?}");
    }
}
