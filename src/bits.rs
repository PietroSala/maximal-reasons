//! Sets of small numbers kept as bits, so that inclusion is a subset test.

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Bits(Vec<u64>);

impl Bits {
    /// The empty set of numbers below `len`.
    pub fn new(len: usize) -> Bits {
        Bits(vec![0; len.div_ceil(64)])
    }

    /// The set of all the numbers below `len`.
    pub fn full(len: usize) -> Bits {
        let mut bits = Bits(vec![!0; len.div_ceil(64)]);
        if !len.is_multiple_of(64) {
            *bits.0.last_mut().unwrap() = (1 << (len % 64)) - 1;
        }
        bits
    }

    pub fn insert(&mut self, i: usize) {
        self.0[i / 64] |= 1 << (i % 64);
    }

    /// Keeps the numbers that are also in `other`.
    pub fn keep(&mut self, other: &Bits) {
        for (a, b) in self.0.iter_mut().zip(&other.0) {
            *a &= b;
        }
    }

    pub fn contains(&self, i: usize) -> bool {
        self.0[i / 64] >> (i % 64) & 1 == 1
    }

    pub fn subset_of(&self, other: &Bits) -> bool {
        self.0.iter().zip(&other.0).all(|(a, b)| a & !b == 0)
    }
}

/// Some sets of numbers below the same bound, to be asked which of them lie in a set, and whether
/// one of them has a set in it.
///
/// For each of the two tests a set of the table is on watch at one number that makes it fail: at
/// one of its numbers for the first, as long as that is not in the set asked; at a number that it
/// does not have for the second, as long as that is in the set asked. A set on watch at a number
/// that does not fail is read, and goes on watch at one that does, if there is one: if not, the test
/// holds. The sets that are asked one after the other are much alike, so most of the sets of the
/// table stay where they are and are not looked at.
pub struct Table {
    len: usize,
    width: usize,
    /// The words of the sets, by their key; the key of each set in the table, in their order; and
    /// for each key the place of its set, or `GONE`.
    rows: Vec<u64>,
    keys: Vec<u32>,
    place: Vec<u32>,
    /// The keys with no set. A key is free again when it is on watch no more.
    free: Vec<u32>,
    watched: Vec<u8>,
    inside: Watch,
    around: Watch,
}

const GONE: u32 = u32::MAX;

/// The keys on watch at each number; the last place is for the sets that nothing makes fail.
struct Watch {
    /// Whether it is used: it is made when its test is first asked.
    on: bool,
    at: Vec<Vec<u32>>,
    /// The numbers with a key on watch, as bits.
    filled: Vec<u64>,
}

impl Watch {
    fn new(len: usize) -> Watch {
        Watch { on: false, at: vec![Vec::new(); len + 1], filled: vec![0; (len + 1).div_ceil(64)] }
    }

    fn put(&mut self, number: usize, key: u32) {
        self.at[number].push(key);
        self.filled[number / 64] |= 1 << (number % 64);
    }
}

/// The least number of a set given by its words, or `none`.
fn least(words: impl Iterator<Item = u64>, none: usize) -> usize {
    let first = words.enumerate().find(|&(_, word)| word != 0);
    first.map_or(none, |(place, word)| 64 * place + word.trailing_zeros() as usize)
}

impl Table {
    /// The empty table of sets of numbers below `len`.
    pub fn new(len: usize) -> Table {
        Table {
            len,
            width: len.div_ceil(64),
            rows: Vec::new(),
            keys: Vec::new(),
            place: Vec::new(),
            free: Vec::new(),
            watched: Vec::new(),
            inside: Watch::new(len),
            around: Watch::new(len),
        }
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    fn row(&self, key: u32) -> &[u64] {
        &self.rows[key as usize * self.width..(key as usize + 1) * self.width]
    }

    /// The word `at` of the numbers below `len` that are not in a set with this word.
    fn others(&self, at: usize, word: u64) -> u64 {
        let all = if at + 1 == self.width && !self.len.is_multiple_of(64) {
            (1 << (self.len % 64)) - 1
        } else {
            !0
        };
        !word & all
    }

    pub fn push(&mut self, set: &Bits) {
        assert_eq!(set.0.len(), self.width);
        let key = self.free.pop().unwrap_or(self.place.len() as u32);
        if key as usize == self.place.len() {
            self.rows.extend_from_slice(&set.0);
            self.place.push(0);
            self.watched.push(0);
        } else {
            self.rows[key as usize * self.width..][..self.width].copy_from_slice(&set.0);
        }
        self.place[key as usize] = self.keys.len() as u32;
        self.keys.push(key);
        if self.inside.on {
            self.watch_inside(key);
        }
        if self.around.on {
            self.watch_around(key);
        }
    }

    fn watch_inside(&mut self, key: u32) {
        let number = least(self.row(key).iter().copied(), self.len);
        self.inside.put(number, key);
        self.watched[key as usize] += 1;
    }

    fn watch_around(&mut self, key: u32) {
        let others = self.row(key).iter().enumerate().map(|(at, &word)| self.others(at, word));
        let number = least(others, self.len);
        self.around.put(number, key);
        self.watched[key as usize] += 1;
    }

    /// Takes the set number `at` out; the last one takes its place.
    pub fn swap_remove(&mut self, at: usize) {
        let key = self.keys.swap_remove(at);
        self.place[key as usize] = GONE;
        if let Some(&moved) = self.keys.get(at) {
            self.place[moved as usize] = at as u32;
        }
        if self.watched[key as usize] == 0 {
            self.free.push(key);
        }
    }

    /// A key that was on watch is so no more, in one of the two tests; its set has gone.
    fn leave(&mut self, key: u32) {
        self.watched[key as usize] -= 1;
        if self.watched[key as usize] == 0 {
            self.free.push(key);
        }
    }

    /// The numbers of all the sets that lie in `set`, in increasing order.
    pub fn all_inside(&mut self, set: &Bits) -> Vec<usize> {
        if !self.inside.on {
            self.inside.on = true;
            for key in self.keys.clone() {
                self.watch_inside(key);
            }
        }
        let mut found = Vec::new();
        for word in 0..self.inside.filled.len() {
            // the numbers of the set, and the last place
            let mut asked = set.0.get(word).copied().unwrap_or(0);
            if self.len / 64 == word {
                asked |= 1 << (self.len % 64);
            }
            let mut numbers = self.inside.filled[word] & asked;
            while numbers != 0 {
                let number = 64 * word + numbers.trailing_zeros() as usize;
                numbers &= numbers - 1;
                let mut keys = std::mem::take(&mut self.inside.at[number]);
                keys.retain(|&key| {
                    if self.place[key as usize] == GONE {
                        self.leave(key);
                        return false;
                    }
                    let out = self.row(key).iter().zip(&set.0).map(|(a, b)| a & !b);
                    match least(out, usize::MAX) {
                        usize::MAX => {
                            found.push(self.place[key as usize] as usize);
                            true
                        }
                        other => {
                            self.inside.put(other, key);
                            false
                        }
                    }
                });
                if keys.is_empty() {
                    self.inside.filled[word] &= !(1 << (number % 64));
                }
                self.inside.at[number] = keys;
            }
        }
        found.sort_unstable();
        found
    }

    /// Whether `set` lies in one of the sets.
    pub fn any_around(&mut self, set: &Bits) -> bool {
        if !self.around.on {
            self.around.on = true;
            for key in self.keys.clone() {
                self.watch_around(key);
            }
        }
        for word in 0..self.around.filled.len() {
            // the numbers that are not in the set, and the last place
            let mut numbers = self.around.filled[word] & !set.0.get(word).copied().unwrap_or(0);
            while numbers != 0 {
                let number = 64 * word + numbers.trailing_zeros() as usize;
                numbers &= numbers - 1;
                while let Some(&key) = self.around.at[number].last() {
                    if self.place[key as usize] == GONE {
                        self.around.at[number].pop();
                        self.leave(key);
                        continue;
                    }
                    let out = set.0.iter().zip(self.row(key)).map(|(a, b)| a & !b);
                    let other = least(out, usize::MAX);
                    if other == usize::MAX {
                        return true;
                    }
                    self.around.at[number].pop();
                    self.around.put(other, key);
                }
                self.around.filled[word] &= !(1 << (number % 64));
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::{Bits, Table};

    /// The tests of a table are those of its sets one by one, whatever goes in and out of it.
    #[test]
    fn a_table_is_a_list_of_sets() {
        let mut word = 0x9e37_79b9_7f4a_7c15_u64;
        let mut draw = |n: usize| {
            word ^= word << 13;
            word ^= word >> 7;
            word ^= word << 17;
            (word >> 33) as usize % n
        };
        for len in [0, 1, 60, 64, 65, 128, 130, 400] {
            let (mut table, mut list) = (Table::new(len), Vec::<Bits>::new());
            let mut held = 0;
            for step in 0..600 {
                let mut set = Bits::new(len);
                let dense = draw(4);
                for i in 0..len {
                    let inside = match dense {
                        0 => draw(40) == 0,
                        1 => draw(2) == 0,
                        2 => draw(40) != 0,
                        _ => i % 64 > 2 || draw(3) == 0,
                    };
                    if inside {
                        set.insert(i);
                    }
                }
                let inside: Vec<usize> =
                    (0..list.len()).filter(|&at| list[at].subset_of(&set)).collect();
                assert_eq!(table.all_inside(&set), inside);
                let around = list.iter().any(|other| set.subset_of(other));
                assert_eq!(table.any_around(&set), around);
                held += usize::from(around) + inside.len();
                if step % 5 == 4 {
                    let at = draw(list.len());
                    table.swap_remove(at);
                    list.swap_remove(at);
                } else {
                    table.push(&set);
                    list.push(set);
                }
                assert_eq!((table.len(), table.is_empty()), (list.len(), list.is_empty()));
            }
            assert!(held > 0);
        }
    }

    #[test]
    fn inclusion() {
        let mut a = Bits::new(130);
        let mut b = Bits::new(130);
        assert!(a.subset_of(&b) && b.subset_of(&a));
        a.insert(3);
        a.insert(129);
        b.insert(3);
        assert!(a.contains(129) && !a.contains(64));
        assert!(b.subset_of(&a));
        assert!(!a.subset_of(&b));
        b.insert(64);
        assert!(!b.subset_of(&a));
    }

    #[test]
    fn all_the_numbers_and_what_is_kept_of_them() {
        for len in [0, 1, 63, 64, 65, 130] {
            // one by one they make the same set, with no bit beyond the last number
            let full = Bits::full(len);
            let mut all = Bits::new(len);
            assert!(all.subset_of(&full));
            (0..len).for_each(|i| all.insert(i));
            assert_eq!(all, full);
        }
        let mut a = Bits::full(130);
        let mut b = Bits::new(130);
        for i in [0, 5, 63, 64, 129] {
            b.insert(i);
        }
        a.keep(&b);
        assert_eq!(a, b);
    }
}
