#!/usr/bin/env python3
"""Plant faults in copies of the program, and require the tests to catch every one of them.

    python3 tests/planted_faults.py                      every fault, in four copies at a time
    python3 tests/planted_faults.py "the multipliers:"    the faults whose names hold one of the words

A fault is one replacement in one source file. For each fault the script copies the program and its tests to
a temporary folder, with links to the instances and to the scripts, plants the fault there and runs `cargo
test`: some test must fail. Without a fault, the tests must pass on the copy. The text to replace must occur
exactly once, so a change of the program that moves a fault away from its place is noticed here.

The faults are in groups, by the beginning of their names: "the tableau", "the certificate", "the line of a
run", "the drawn child", "the reading" of an instance, "the integers", "the search", and then the shortcuts of
the program: "the sums" by differences, "what is kept" of a box, "the multipliers" and "the passes" over a part
of the features, "the halves" of a box, "the memory", "the waiting" of a box for an open leaf, "the exact test"
on the cells that an extension adds; and "what is told" of a run to the page that follows it.

A fault of a shortcut may change no answer and only waste work: it forgets what is known of a box, or makes a
bound larger than it need be. The tests of the module compare the shortcut with the plain way, so they catch
these faults too.

With --first the tests of a copy stop at the first file in which one fails: a fault is caught as well, in less
time, and the failed tests of the other files are not named. With --test FILE only one file of the folder
tests is run, and with --lib only the tests of the modules. The program itself holds no code for the faults.
"""
import argparse
import concurrent.futures
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COPIED = ["Cargo.toml", "Cargo.lock", "src", "tests", "web"]
LINKED = ["ensembles", "small", "scripts"]  # the tests only read them

# name, file of the folder src, the text of the program, the text of the fault
FAULTS = [
    # The tableau
    ("the tableau: the threshold of the root of the tree, not of the node of the split", "tableau.rs",
     "            if !goes_on {\n",
     "            if true {\n"),
    ("the tableau: the next threshold of the feature", "tableau.rs",
     "                u = Some((f, q, left));\n",
     "                u = Some((f, q + 1, left));\n"),
    ("the tableau: a commitment child whose inner box holds the counterexample", "tableau.rs",
     "        let commitment = if counterexample.iter().all(|&leaf| reached.contains(leaf)) {\n",
     "        let commitment = if false {\n"),
    ("the tableau: with the order commitment, the renunciation child first", "tableau.rs",
     "            Order::Commitment => true,\n",
     "            Order::Commitment => false,\n"),
    ("the tableau: a question that the memory answers is counted", "tableau.rs",
     "            if self.options.memory && self.counterexamples.any_in(&v.inner) {\n",
     "            if self.options.memory && self.counterexamples.any_in(&v.inner) {\n"
     "                self.questions += 1;\n"),
    ("the tableau: with no memory, its counterexamples are looked at", "tableau.rs",
     "            if self.options.memory && self.counterexamples.any_in(&v.inner) {\n",
     "            if self.counterexamples.any_in(&v.inner) {\n"),

    # The certificate and the counts of a run
    ("the certificate: without (a), a box that enters the history below a larger one is maximal", "tableau.rs",
     "                let larger = self.crossed.any_around(&crossed);\n",
     "                let larger = false;\n"),
    ("the certificate: without (a), a box stays maximal when a larger one enters the history", "tableau.rs",
     "                    for at in self.crossed.all_inside(&crossed).into_iter().rev() {\n",
     "                    for at in self.crossed.all_inside(&crossed).into_iter().rev().take(0) {\n"),
    ("the certificate: without (b), the open leaves are not looked at", "tableau.rs",
     "            if first.is_some_and(|w| found.cells.lies_in(&w.outer)) {\n",
     "            if false {\n"),
    ("the certificate: the progress counts all the history, not its maximal boxes", "tableau.rs",
     "            self.progress.push((self.nodes, self.maximal.len(), self.certified));\n",
     "            self.progress.push((self.nodes, self.history.len(), self.certified));\n"),

    # The line of a run
    ("the line of a run: the node that closes with a box for the one that certifies it", "output.rs",
     "                node(m.certified)\n",
     "                node(m.closed)\n"),
    ("the line of a run: the last cell of an interval before the first", "output.rs",
     "        (0..b.lo.len()).map(|f| format!(\"[{},{}]\", b.lo[f], b.hi[f])).collect();\n",
     "        (0..b.lo.len()).map(|f| format!(\"[{},{}]\", b.hi[f], b.lo[f])).collect();\n"),
    ("the line of a run: the progress of a run that ended, not of one that stopped", "output.rs",
     "    if !outcome.ended {\n",
     "    if outcome.ended {\n"),

    # The order drawn
    ("the drawn child: the commitment child one time in four", "tableau.rs",
     "            Order::Drawn => self.draws.next() & 1 == 0,\n",
     "            Order::Drawn => self.draws.next() & 3 == 0,\n"),
    ("the drawn child: always the commitment child", "tableau.rs",
     "            Order::Drawn => self.draws.next() & 1 == 0,\n",
     "            Order::Drawn => true,\n"),
    ("the drawn child: a number is drawn at every node, not at a split with two children", "tableau.rs",
     "        let commitment_first = match self.options.order {\n",
     "        self.draws.next();\n        let commitment_first = match self.options.order {\n"),

    # The reading of an instance
    ("the reading: thresholds that are not in strictly increasing order", "model.rs",
     "                if below.is_some_and(|below| below.compare(&value) != Ordering::Less) {\n",
     "                if false {\n"),
    ("the reading: thresholds compared digit by digit when one has more digits before the point", "model.rs",
     "            a.whole.len().cmp(&b.whole.len()).then(a.whole.cmp(b.whole)).then(a.part.cmp(b.part))\n",
     "            a.whole.cmp(b.whole).then(a.part.cmp(b.part))\n"),
    ("the reading: a tree with more leaves than a word has bits", "model.rs",
     "            if count > MOST_LEAVES {\n",
     "            if count > MOST_LEAVES + 1 {\n"),
    ("the reading: more thresholds than 16 bits hold twice", "model.rs",
     "const MOST_CELLS: usize = 32_767;\n",
     "const MOST_CELLS: usize = 65_535;\n"),

    # The integers of the leaves and the vote
    ("the integers: a tie goes to the greatest class", "model.rs",
     "            if score[c] > score[best] {\n",
     "            if score[c] >= score[best] {\n"),
    ("the integers: cut to 64 bits when they are read", "model.rs",
     "                        values.iter().map(Json::wide).collect::<Result<_, _>>()?;\n",
     "                        values.iter().map(|v| v.wide().map(|w| w as i64 as i128)).collect::<Result<_, _>>()?;\n"),
    ("the integers: sums that could leave 128 bits", "model.rs",
     "        if reach(&trees).is_none_or(|reach| reach >= WIDE) {\n",
     "        if false {\n"),
    ("the integers: a search in 64 bits when the sums do not fit", "model.rs",
     "            narrow: reach(&trees).is_some_and(|reach| reach < NARROW),\n",
     "            narrow: true,\n"),
    ("the integers: the vote adds them cut to 64 bits", "model.rs",
     "                score[c] += value;\n",
     "                score[c] += value as i64 as i128;\n"),
    ("the integers: a class against that of the sample, without the trees left out", "model.rs",
     "                rest += first;\n",
     ""),
    ("the integers: a class against that of the sample, a tree left out when two of its leaves are the same",
     "model.rs",
     "            if of_leaves.all(|other| other == first) {\n",
     "            if of_leaves.any(|other| other == first) {\n"),
    ("the integers: a class against that of the sample, in the other order", "model.rs",
     "            |advantage| if class < self.class { vec![advantage, 0] } else { vec![0, advantage] };\n",
     "            |advantage| if class > self.class { vec![advantage, 0] } else { vec![0, advantage] };\n"),

    # The search of a class
    ("the search: a tie read the wrong way", "search.rs",
     "        if self.class < self.model.class {\n",
     "        if self.class > self.model.class {\n"),
    ("the search: a state cut one unit too early", "search.rs",
     "        if !self.beats(state.largest) {\n",
     "        if !self.beats(state.largest - T::of(1)) {\n"),
    ("the search: a state cut one unit too early with more than sixty trees", "search.rs",
     "        if !self.beats(state.largest) {\n",
     "        if !self.beats(state.largest - T::of(i128::from(self.all.len() > 60))) {\n"),
    ("the search: an answer given one unit too early", "search.rs",
     "        } else if self.beats(state.smallest) {\n",
     "        } else if self.beats(state.smallest + T::of(1)) {\n"),
    ("the search: the answer is the greatest cell vector of its state", "search.rs",
     "            Bound::Beaten => return Ok(Some(self.cells(state).lo)),\n",
     "            Bound::Beaten => return Ok(Some(self.cells(state).hi)),\n"),
    ("the search: the first tree whose leaves differ, not one with the fewest", "search.rs",
     "        state.counts.iter().position(|&count| count == fewest).expect(\"the fewest\")\n",
     "        state.counts.iter().position(|&count| count != SAME).expect(\"the fewest\")\n"),
    ("the search: of the trees with the fewest leaves, the last", "search.rs",
     "        state.counts.iter().position(|&count| count == fewest).expect(\"the fewest\")\n",
     "        state.counts.iter().rposition(|&count| count == fewest).expect(\"the fewest\")\n"),
    ("the search: the leaves with the same advantage by decreasing index", "search.rs",
     "            leaves.sort_by_key(|&leaf| std::cmp::Reverse(value(leaf)));\n",
     "            leaves.sort_by_key(|&leaf| std::cmp::Reverse((value(leaf), leaf)));\n"),
    ("the search: only the first three of the other classes", "oracle.rs",
     "        for class in (0..model.class_count()).filter(|&class| class != model.class) {\n",
     "        for class in (0..model.class_count()).filter(|&class| class != model.class).take(3) {\n"),
    ("the search: only the first seven of the other classes", "oracle.rs",
     "        for class in (0..model.class_count()).filter(|&class| class != model.class) {\n",
     "        for class in (0..model.class_count()).filter(|&class| class != model.class).take(7) {\n"),
    ("the search: the limit is on the states of all the searches, not on those of a class", "oracle.rs",
     "            let limit = self.limit.unwrap_or(u64::MAX);\n",
     "            let limit = self.limit.unwrap_or(u64::MAX).saturating_sub(self.states);\n"),
    ("the search: one that stops at its limit says that the class has no solution", "oracle.rs",
     "            found = answer.unwrap_or_else(|Limit| {\n",
     "            found = answer.unwrap_or_else(|Limit| {\n                if !limited {\n"
     "                    return None;\n                }\n"),
    ("the search: what is kept for a model is used for another", "oracle.rs",
     "        if self.kept.as_ref().is_none_or(|kept| kept.model != model.serial) {\n",
     "        if self.kept.is_none() {\n"),

    # The state of a box, and its sums by differences
    ("the sums: the largest without taking away what the tree gave before", "search.rs",
     "                inside.largest = inside.largest + largest - largest_before;\n",
     "                inside.largest = inside.largest + largest;\n"),
    ("the sums: the smallest takes the largest of the tree", "search.rs",
     "                inside.smallest = inside.smallest + smallest - smallest_before;\n",
     "                inside.smallest = inside.smallest + largest - smallest_before;\n"),
    ("the sums: the first tree is not counted again", "search.rs",
     "        for tree in 0..self.all.len() {\n            if inside.reached[tree] != state.reached[tree] {\n",
     "        for tree in 1..self.all.len() {\n            if inside.reached[tree] != state.reached[tree] {\n"),
    ("the sums: a tree is counted again only if it loses two leaves or more", "search.rs",
     "            if inside.reached[tree] != state.reached[tree] {\n",
     "            if inside.reached[tree].count_ones() + 1 < state.reached[tree].count_ones() {\n"),
    ("the sums: the number of the leaves of a tree is that of the state before", "search.rs",
     "                inside.counts[tree] = count;\n",
     ""),
    ("the sums: the smallest advantage is that of the last leaf of the tree, reached or not", "search.rs",
     "        let smallest = of_tree[(Word::BITS - 1 - reached.leading_zeros()) as usize];\n",
     "        let smallest = of_tree[(Word::BITS - 1 - self.all[tree].leading_zeros()) as usize];\n"),
    ("the sums: a leaf goes out one cell too early", "search.rs",
     "                            word |= Word::from(value + other <= last) << place;\n",
     "                            word |= Word::from(value + other < last.max(1)) << place;\n"),
    ("the sums: a leaf goes out one cell too late", "search.rs",
     "                            word |= Word::from(value + other <= last) << place;\n",
     "                            word |= Word::from(value + other <= last + 1) << place;\n"),
    ("the sums: the box is not made smaller by an end that takes one cell", "search.rs",
     "            if value > state.ends[end] {\n",
     "            if value > state.ends[end] + 1 {\n"),
    ("the sums: the box asked is read without its ends of one cell", "search.rs",
     "            if value > 0 {\n                self.restrict(&mut state.reached, end, value);\n",
     "            if value > 1 {\n                self.restrict(&mut state.reached, end, value);\n"),

    # What is kept of a box
    ("what is kept: a state holds no solution before its leaves are tried", "search.rs",
     "        let before = *left;\n",
     "        let before = *left;\n        if let Some(Help { learnt, .. }) = help.as_deref_mut() {\n"
     "            learnt.none_in(&state.ends);\n        }\n"),
    ("what is kept: a state that the multipliers do not cut holds no solution", "search.rs",
     "                if multipliers.cut(&self.cells(state), self.all.len(), self.leaves(state)) {\n"
     "                    learnt.none_in(&state.ends);\n",
     "                let cut = multipliers.cut(&self.cells(state), self.all.len(), self.leaves(state));\n"
     "                learnt.none_in(&state.ends);\n                if cut {\n"),
    ("what is kept: a solution is kept as a box with no solution", "search.rs",
     "            learnt.all_in(&scratch.ends);\n",
     "            learnt.none_in(&scratch.ends);\n"),
    ("what is kept: with a solution, the points that reach its leaves but in the first tree", "search.rs",
     "            for (tree, word) in scratch.reached.iter().enumerate() {\n",
     "            for (tree, word) in scratch.reached.iter().enumerate().skip(1) {\n"),
    ("what is kept: of a solution, its cell vector alone", "search.rs",
     "            scratch.ends.fill(0);\n",
     ""),
    ("what is kept: nothing of a question with no solution", "search.rs",
     "                if !learnt.holds_none(ends) {\n",
     "                if false {\n"),
    ("what is kept: a box lies in one that it passes by one cell", "learnt.rs",
     "                        |&&(column, number): &&(u16, u16)| number > row[usize::from(column)];\n",
     "                        |&&(column, number): &&(u16, u16)| number > row[usize::from(column)] + 1;\n"),
    ("what is kept: a box is not looked at where its end is the one asked", "learnt.rs",
     "            let to = first + usize::from(number) + 1;\n",
     "            let to = first + usize::from(number);\n"),
    ("what is kept: a box goes on watch at an end that does not keep it out", "learnt.rs",
     "                    self.watch(kept, self.first[usize::from(column)] + usize::from(number));\n",
     "                    self.watch(kept, self.first[usize::from(column)] + usize::from(number) + 1);\n"),
    ("what is kept: a box is asked whether it lies in itself", "learnt.rs",
     "            if other {\n",
     "            if other || matches!(self.at_most(&row, u64::MAX), Ok(Some(_))) {\n"),
    ("what is kept: two boxes meet if the first cells of one are those of the other", "learnt.rs",
     "            self.row[end] = self.last[end] - ends[end ^ 1];\n",
     "            self.row[end] = self.last[end] - ends[end];\n"),
    ("what is kept: of a box, only its first end", "learnt.rs",
     "        numbers.sort_by_key(share);\n        let Some(&(column, number)) = numbers.first() else {\n",
     "        numbers.sort_by_key(share);\n        numbers.truncate(1);\n"
     "        let Some(&(column, number)) = numbers.first() else {\n"),
    ("what is kept: a question that is left half way is answered with no", "learnt.rs",
     "                        return Err(Unfinished);\n",
     "                        return Ok(None);\n"),
    ("what is kept: by columns, a new box is not put there", "learnt.rs",
     "            columns.push(ends);\n",
     ""),
    ("what is kept: by columns, a box that ends just before the first cell is met", "learnt.rs",
     "            let least = usize::from(self.last[end] - ends[end]) + 1;\n",
     "            let least = usize::from(self.last[end] - ends[end]) + 2;\n"),
    ("what is kept: by columns, there are boxes in the places after the last", "learnt.rs",
     "                missed[to - from - 1] = !0 << (self.len % 64);\n",
     "                missed[to - from - 1] = 0;\n"),
    ("what is kept: by columns, only the parts after that of the last answer", "learnt.rs",
     "        let found = (first..parts).chain(0..first).find(|&part| meets(part));\n",
     "        let found = (first..parts).find(|&part| meets(part));\n"),
    ("what is kept: the boxes used last are forgotten first", "learnt.rs",
     "        numbers.sort_by_key(|&number| std::cmp::Reverse((self.rows[number as usize].used, number)));\n",
     "        numbers.sort_by_key(|&number| (self.rows[number as usize].used, number));\n"),

    # The multipliers
    ("the multipliers: an advantage rounded down by the scale", "multipliers.rs",
     "        let to_scale = |value: i128| -(-(value << up) >> down) as i64;\n",
     "        let to_scale = |value: i128| ((value << up) >> down) as i64;\n"),
    ("the multipliers: a tree whose leaves do not differ gives nothing", "multipliers.rs",
     "                given_by_the_others += value[start];\n",
     ""),
    ("the multipliers: what a tree says is not kept near zero", "multipliers.rs",
     "            self.give(f, FAR);\n",
     "            self.give(f, i64::MAX);\n"),
    ("the multipliers: the mean one unit lower", "multipliers.rs",
     "                    now = sum.div_euclid(count);\n",
     "                    now = sum.div_euclid(count) - 1;\n"),
    ("the multipliers: what the division loses is not counted", "multipliers.rs",
     "            bound += count - 1; // the most that the division has lost on a cell\n",
     ""),
    ("the multipliers: a tree is counted in the mean one cell late", "multipliers.rs",
     "                mean[cuts[k] - lo] += piece[k] - piece[k - 1];\n",
     "                let cells = mean.len();\n"
     "                mean[(cuts[k] - lo + 1).min(cells - 1)] += piece[k] - piece[k - 1];\n"),
    ("the multipliers: a piece has the mean of its first cell, not the largest of its cells", "multipliers.rs",
     "                    let of_piece = mean[cuts[k] - lo..cuts[k + 1] - lo].iter().max();\n",
     "                    let of_piece = mean[cuts[k] - lo..cuts[k + 1] - lo].first();\n"),
    ("the multipliers: the first piece has the mean of the first cell of the box", "multipliers.rs",
     "                piece[0] = before[cuts[1] - lo - 1] - piece[0];\n",
     "                piece[0] = before[0] - piece[0];\n"),
    ("the multipliers: the last piece has the mean of the last cell of the box", "multipliers.rs",
     "                piece[end] = after[cuts[end] - lo] - piece[end];\n",
     "                piece[end] = mean[mean.len() - 1] - piece[end];\n"),
    ("the multipliers: a leaf takes the multiplier of its first piece, not the largest", "multipliers.rs",
     "                    let new = *piece[from..=to].iter().max().expect(\"a leaf that the box reaches\");\n",
     "                    let new = *piece[from..=to].first().expect(\"a leaf that the box reaches\");\n"),
    ("the multipliers: a new part is added and the old one is not taken away", "multipliers.rs",
     "                    value[i] += new - part[leaves[i]];\n",
     "                    value[i] += new;\n"),
    ("the multipliers: a box that can just reach what the class needs is cut", "multipliers.rs",
     "        self.over(b, count, reached, RATE) < 0\n",
     "        self.over(b, count, reached, RATE) <= 0\n"),
    ("the multipliers: one pass for each box", "multipliers.rs",
     "            if bound < need || last.saturating_sub(bound).saturating_mul(rate) <= bound - need {\n",
     "            if true {\n"),
    ("the multipliers: they move away from zero, from a box to the next", "multipliers.rs",
     "                let first = part[leaves[of_tree.start]];\n",
     "                let first = 0;\n"),
    ("the passes: a feature with one tree gives its part and has no step", "multipliers.rs",
     "        for list in taking.iter().filter(|list| list.len() > 1) {\n",
     "        for list in taking.iter() {\n"),
    ("the passes: a feature with two trees is left out", "multipliers.rs",
     "            if self.now.taking[f].len() < 2 {\n",
     "            if self.now.taking[f].len() < 3 {\n"),
    ("the passes: a test tells the leaves apart only if two or more are on its left", "multipliers.rs",
     "                apart |= u64::from(word & left != 0 && word & right != 0) << pair;\n",
     "                apart |= u64::from((word & left).count_ones() > 1 && word & right != 0) << pair;\n"),
    ("the passes: a test takes part with its leaves on one side only", "multipliers.rs",
     "                apart |= u64::from(word & left != 0 && word & right != 0) << pair;\n",
     "                apart |= u64::from(word & left != 0) << pair;\n"),
    ("the passes: of the features of a tree, only the first", "multipliers.rs",
     "                apart &= apart - 1;\n",
     "                apart = 0;\n"),
    ("the passes: a feature takes part with the parts of the leaves of another", "multipliers.rs",
     "                let part = &mut self.part[self.pairs[at].first..];\n",
     "                let part = &mut self.part[self.pairs[self.of_tree[0].start].first..];\n"),
    ("the passes: a test takes part with the first feature of its tree", "multipliers.rs",
     "                    Some((left, right, of_feature.expect(\"a feature that the tree tests\") as u32))\n",
     "                    of_feature.map(|_| (left, right, 0))\n"),

    # The search by halves: what the bound takes away from a box, the cuts, and the search itself
    ("the halves: a cell on which the trees can just give enough is taken away", "multipliers.rs",
     "            let least = of_list + taking[f].len() as i64 - 1 - over;\n",
     "            let least = of_list + taking[f].len() as i64 - over;\n"),
    ("the halves: a cell stays for the units of its own feature", "multipliers.rs",
     "            let least = of_list + taking[f].len() as i64 - 1 - over;\n",
     "            let least = of_list - over;\n"),
    ("the halves: nothing is taken away on a feature with one tree", "multipliers.rs",
     "            let least = of_list + taking[f].len() as i64 - 1 - over;\n",
     "            if taking[f].len() < 2 {\n                continue;\n            }\n"
     "            let least = of_list + taking[f].len() as i64 - 1 - over;\n"),
    ("the halves: what a tree gives on a cell is kept near zero, as in a pass", "multipliers.rs",
     "        self.give(f, i64::MAX);\n",
     "        self.give(f, FAR);\n"),
    ("the halves: a tree alone on a feature gives less, by multipliers that it does not have", "multipliers.rs",
     "                let own = if alone { 0 } else { part[leaves[i]] };\n",
     "                let own = part[leaves[i]];\n"),
    ("the halves: the point has the last of the cells with the most", "multipliers.rs",
     "            cells[f] += mean.iter().position(|given| given == largest).expect(\"the largest\");\n",
     "            cells[f] += mean.iter().rposition(|given| given == largest).expect(\"the largest\");\n"),
    ("the halves: a cut below the first cell of the box", "multipliers.rs",
     "                let inside = cuts.iter().filter(|&&cell| lo < cell && cell <= hi);\n",
     "                let inside = cuts.iter().filter(|&&cell| lo <= cell && cell <= hi);\n"),
    ("the halves: the cut with the largest loss", "multipliers.rs",
     "            let Some(&(loss, _)) = of_trees.first() else {\n",
     "            of_trees.reverse();\n            let Some(&(loss, _)) = of_trees.first() else {\n"),
    ("the halves: of the cuts with the same loss, the first", "multipliers.rs",
     "                cell: of_trees[ties / 2].1,\n",
     "                cell: of_trees[ties * 0].1,\n"),
    ("the halves: the cuts are tried in the order of the features", "multipliers.rs",
     "        all.sort_unstable();\n",
     ""),
    ("the halves: a state holds no solution if one of its sides holds none", "search/halves.rs",
     "                let Some(below) = open.pop() else {\n",
     "                let Some(below) = open.pop() else {\n                    if over >= 0 {\n"
     "                        return Ok(None);\n                    }\n"),
    ("the halves: only the first side of a cut is searched", "search/halves.rs",
     "            state = second.state;\n",
     "            state = second.state;\n            if over >= 0 {\n                return Ok(None);\n            }\n"),
    ("the halves: a cell is on no side of its cut", "search/halves.rs",
     "        above.lo[cut.feature] = cut.cell;\n",
     "        above.lo[cut.feature] = (cut.cell + 1).min(above.hi[cut.feature]);\n"),
    ("the halves: the point that is tried is said to be a solution", "search/halves.rs",
     "                let solved = self.is_solution(&cells);\n",
     "                let solved = self.is_solution(&cells) || over >= 0;\n"),
    ("the halves: a box that can just reach what the class needs holds no solution", "search/halves.rs",
     "            if over < 0 {\n",
     "            if over <= 0 {\n"),
    ("the halves: the passes are not counted", "search/halves.rs",
     "            *passes = passes.checked_sub(multipliers.passes - made).ok_or(Silent)?;\n",
     "            *passes = passes.checked_sub(made - made).ok_or(Silent)?;\n"),
    ("the halves: the cut that takes least from the two bounds", "search/halves.rs",
     "                if best.as_ref().is_none_or(|(most, _)| gains > *most) {\n",
     "                if best.as_ref().is_none_or(|(most, _)| gains < *most) {\n"),
    ("the halves: a state is never searched by halves", "search.rs",
     "            if word == 0 || visited < wait {\n",
     "            if word == 0 || visited < wait || visited > 0 {\n"),
    ("the halves: three passes, not three for each state", "search.rs",
     "                match self.halves(state, multipliers, &mut (PASSES * visited)) {\n",
     "                match self.halves(state, multipliers, &mut PASSES.clone()) {\n"),
    ("the halves: a state on which the search by halves is silent is left", "search.rs",
     "                    Err(Silent) => {}\n",
     "                    Err(Silent) => return Ok(None),\n"),
    ("the halves: a state with a solution is left", "search.rs",
     "                    Ok(Some(cells)) => self.learn(&cells, &mut inside[0], learnt),\n",
     "                    Ok(Some(_)) => return Ok(None),\n"),
    ("the halves: a state is asked again after every leaf", "search.rs",
     "                wait = AGAIN * visited;\n",
     "                wait = visited;\n"),

    # The memory: its watches, and the counterexamples as boxes
    ("the memory: a box that enters later is not on watch among those that hold others", "bits.rs",
     "        if self.around.on {\n            self.watch_around(key);\n        }\n",
     ""),
    ("the memory: a box that enters later is not on watch among those that others hold", "bits.rs",
     "        if self.inside.on {\n            self.watch_inside(key);\n        }\n",
     ""),
    ("the memory: the numbers with boxes on watch forget those that stay", "bits.rs",
     "                if keys.is_empty() {\n",
     "                if true {\n"),
    ("the memory: the last place is not looked at, where nothing makes a set fail", "bits.rs",
     "                asked |= 1 << (self.len % 64);\n",
     ""),
    ("the memory: a key is given again while it is on watch", "bits.rs",
     "        if self.watched[key as usize] == 0 {\n            self.free.push(key);\n        }\n    }\n\n"
     "    /// A key that was on watch",
     "        self.free.push(key);\n    }\n\n    /// A key that was on watch"),
    ("the memory: a set that takes the place of another keeps its old place", "bits.rs",
     "            self.place[moved as usize] = at as u32;\n",
     ""),
    ("the memory: the sets found are not in order", "bits.rs",
     "        found.sort_unstable();\n",
     ""),
    ("the memory: a set goes on watch at a number that does not make it fail", "bits.rs",
     "        let number = least(others, self.len);\n",
     "        let number = least(others, self.len).saturating_sub(1);\n"),
    ("the memory: the box of a counterexample without the box of its first leaf", "tableau.rs",
     "        model.meet(leaves, &mut common);\n",
     "        model.meet(&leaves[leaves.len().min(1)..], &mut common);\n"),
    ("the memory: the oldest counterexamples are forgotten", "tableau.rs",
     "        Counterexamples { boxes: Regions::all(&frame), frame }\n",
     "        Counterexamples { boxes: Regions::new(&frame, 1 << 10), frame }\n"),
    ("the memory: the profile of a box that goes out stays", "tableau.rs",
     "                        self.profiles.swap_remove(at);\n",
     "                        self.profiles.swap_remove(self.profiles.len() - 1);\n"),

    # The open leaf for which a box waits
    ("the waiting: for the newest open leaf that contains the box, not for the oldest", "tableau.rs",
     "                    match self.open.iter().position(|w| b.lies_in(&w.outer)) {\n",
     "                    match self.open.iter().rposition(|w| b.lies_in(&w.outer)) {\n"),
    ("the waiting: a new box waits for the leaf that is decided, whatever is open", "tableau.rs",
     "                        Some(oldest) => self.waiting[oldest].push(place),\n",
     "                        Some(_) => self.waiting_for_next.push(place),\n"),
    ("the waiting: for the child decided first, when the other contains the box too", "tableau.rs",
     "            if other.is_some_and(|w| found.cells.lies_in(&w.outer)) {\n",
     "            if other.is_some_and(|w| found.cells.lies_in(&w.outer))\n"
     "                && !first.is_some_and(|w| found.cells.lies_in(&w.outer))\n            {\n"),
    ("the waiting: a box with a larger one in the history is certified", "tableau.rs",
     "            if found.larger {\n                continue;\n            }\n",
     ""),
    ("the waiting: the boxes of a leaf that closes wait no more", "tableau.rs",
     "                self.waiting_for_next = self.waiting.pop().unwrap_or_default();\n",
     "                self.waiting.pop();\n"),
    ("the waiting: the boxes of the child left open go to that decided next", "tableau.rs",
     "                self.waiting.push(for_other);\n",
     "                self.waiting.push(Vec::new());\n                self.waiting_for_next.extend(for_other);\n"),

    # What is told of a run while it goes
    ("what is told: not that a larger box replaces another", "tableau.rs",
     "                            changes.push((self.nodes, Change::Replaced(smaller)));\n",
     ""),
    ("what is told: a box as found at the node before", "tableau.rs",
     "                        changes.push((self.nodes, Change::Found(place, b.clone())));\n",
     "                        changes.push((self.nodes - 1, Change::Found(place, b.clone())));\n"),
    ("what is told: a certificate before the checks of the leaves that are open", "tableau.rs",
     "            if other.is_some_and(|w| found.cells.lies_in(&w.outer)) {\n",
     "            if let Some(changes) = &mut self.changes {\n"
     "                changes.push((node, Change::Certified(place)));\n"
     "            }\n"
     "            if other.is_some_and(|w| found.cells.lies_in(&w.outer)) {\n"),
    ("what is told: that the run has ended when only one leaf is open", "tableau.rs",
     "        self.next.is_none()\n",
     "        self.open.is_empty()\n"),

    # The exact test
    ("the exact test: the extensions at the upper ends are not asked", "tableau.rs",
     "            let above = (hi[f] < model.thresholds[f]).then(|| (lower + 1, hi[f] + 1));\n",
     "            let above = (hi[f] < model.thresholds[f] && false).then(|| (lower + 1, hi[f] + 1));\n"),
    ("the exact test: a box with an extension that is a reason is said maximal", "tableau.rs",
     "                        maximal = false;\n",
     "                        maximal = true;\n"),
    ("the exact test: its questions are counted twice", "tableau.rs",
     "                questions += 1;\n",
     "                questions += 2;\n"),
    ("the exact test: a question is not counted when a counterexample of the run answers it", "tableau.rs",
     "                questions += 1;\n                if met[end] {\n                    continue;\n                }\n",
     "                if met[end] {\n                    continue;\n                }\n                questions += 1;\n"),
    ("the exact test: the counterexamples are looked for at the other end", "tableau.rs",
     "                if met[end] {\n",
     "                if met[end ^ 1] {\n"),
    ("the exact test: the cell added is the last one of the box", "tableau.rs",
     "            let above = (hi[f] < model.thresholds[f]).then(|| (lower + 1, hi[f] + 1));\n",
     "            let above = (hi[f] < model.thresholds[f]).then(|| (lower + 1, hi[f]));\n"),
    ("the exact test: the upper end of a feature before the lower one", "tableau.rs",
     "            for (end, cell) in below.into_iter().chain(above) {\n",
     "            for (end, cell) in above.into_iter().chain(below) {\n"),
    ("the exact test: the features by their number of thresholds, not in their order", "tableau.rs",
     "    sides.sort_unstable();\n",
     ""),
    ("the exact test: a counterexample missed at two ends of the box lies in an extension", "learnt.rs",
     "            met[end] = words.any(|((near, further), twice)| near & !further & !twice != 0);\n",
     "            met[end] = words.any(|((near, further), _)| near & !further != 0);\n"),
    ("the exact test: a counterexample two cells away lies in an extension", "learnt.rs",
     "            met[end] = words.any(|((near, further), twice)| near & !further & !twice != 0);\n",
     "            met[end] = words.any(|((near, _), twice)| near & !twice != 0);\n"),
    ("the exact test: a counterexample found by the test enters with no end", "learnt.rs",
     "                    boxes[word] |= u64::from(one) << bit;\n",
     ""),
]


def cargo_test(folder, options):
    """Runs the tests in a folder: whether they passed, the failed tests, the first messages."""
    chosen = (["--lib"] if options.lib else []) + (["--test", options.test] if options.test else [])
    done = subprocess.run(
        ["cargo", "test", "--offline", "--jobs", str(options.threads)] + chosen
        + ([] if options.first else ["--no-fail-fast"]) + ["--", "--test-threads", str(options.threads)],
        cwd=folder, capture_output=True, text=True)
    output = done.stdout + done.stderr
    failed = sorted(set(re.findall(r"^test (\S+) \.\.\. FAILED$", output, flags=re.M)))
    messages = re.findall(r"panicked at [^\n]*:\n([^\n]*)", output)
    if done.returncode != 0 and not failed:
        messages = [line for line in output.splitlines() if line.startswith("error")][:3]
    return done.returncode == 0, failed, messages


def plant(fault, base, options):
    name, path, old, new = fault
    folder = tempfile.mkdtemp(prefix="planted-fault-", dir=base)
    for item in COPIED:
        source, target = os.path.join(ROOT, item), os.path.join(folder, item)
        shutil.copytree(source, target) if os.path.isdir(source) else shutil.copy(source, target)
    for item in LINKED:
        os.symlink(os.path.join(ROOT, item), os.path.join(folder, item))
    if path is not None:
        path = os.path.join(folder, "src", path)
        with open(path) as f:
            text = f.read()
        if text.count(old) != 1:
            return name, None, [], [f"the text to replace occurs {text.count(old)} times"]
        with open(path, "w") as f:
            f.write(text.replace(old, new))
    result = (name,) + cargo_test(folder, options)
    shutil.rmtree(folder)  # what was built in it is large
    return result


def main():
    parser = argparse.ArgumentParser(description="Plant faults in copies of the program: the tests must catch them.")
    parser.add_argument("words", nargs="*", metavar="WORD", help="only the faults whose names hold one of the words")
    parser.add_argument("--jobs", type=int, default=4, help="the copies tested at the same time (default 4)")
    parser.add_argument("--threads", type=int, default=2, help="the threads of each copy (default 2)")
    parser.add_argument("--first", action="store_true", help="stop at the first file in which a test fails")
    parser.add_argument("--test", metavar="FILE", help="only the tests of one file of the folder tests")
    parser.add_argument("--lib", action="store_true", help="only the tests of the modules")
    options = parser.parse_args()
    if len({fault[0] for fault in FAULTS}) != len(FAULTS):
        sys.exit("two faults with the same name")
    faults = [fault for fault in FAULTS if not options.words or any(word in fault[0] for word in options.words)]
    if not faults:
        sys.exit("no fault has such a name")
    good, caught = True, 0
    with tempfile.TemporaryDirectory() as base, \
            concurrent.futures.ThreadPoolExecutor(max_workers=options.jobs) as pool:
        cases = [("no fault", None, None, None)] + faults
        for name, passed, failed, messages in pool.map(lambda fault: plant(fault, base, options), cases):
            if name == "no fault":
                ok = passed is True
                print(f"{'ok    ' if ok else 'WRONG '} {name}: the tests {'pass' if passed else 'fail'}")
            else:
                ok = passed is False and bool(failed)
                caught += ok
                print(f"{'caught' if ok else 'MISSED'} {name}")
            for test in failed:
                print(f"         failed: {test}")
            for message in messages[:3] if not ok or name != "no fault" else []:
                print(f"         {message[:150]}")
            sys.stdout.flush()
            good = good and ok
    print(f"{caught} of {len(faults)} planted faults are caught")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
