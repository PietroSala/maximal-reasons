# Specification

**Pietro Sala** — Version 1.1 · 2026-12-29

What the program computes, and why each of its shortcuts leaves every answer as it is. The words are those of
the paper: the ensembles and the reasons, the tableau with its memory, the certificate of maximality, and the
oracle as an integer program. *Leaf* alone is a leaf of a tree; a leaf of the tableau is an *open leaf*, or it
is closed.

1. The instance
2. Deciding an open leaf
3. The memory
4. The history, the certificate and the exact test
5. The oracle
6. The line of a run
7. What every run checks
8. A run that is followed, and the page

## 1. The instance

An instance is an ensemble and a sample: one JSON object on one line.

- `id`: the name of the instance.
- `thresholds`: for each feature the increasing list of its thresholds, as decimal numbers in strings: digits,
  with a point and a minus sign if needed, and no exponent. `M` is the number of the thresholds of all the
  features.
- `trees`: for each tree the list of its nodes, the root first. An inner node has the feature `f`, from 0, the
  number `q` of its threshold, from 1, and the places `l` and `r` of its children in the list; a point goes
  left if its value is at most the threshold. A leaf has `v`: one integer for each class.
- `cells`: the cell of the sample on each feature, that is, the number of the thresholds below its value.

Other keys are not read. The instances of the paper also have `vote`, `sample`, the values of the sample, and
`row`, its row in the file of the dataset. The page reads two more keys, if they are there: `features` and
`classes`, the names of the features and of the classes.

The program computes on cells. The cell `k` of a feature lies between its thresholds number `k` and `k + 1`,
and a point goes left at the threshold `q` if its cell is below `q`. A box is an interval of cells for each
feature. The class of a cell vector is the least class with the greatest sum of the integers of the leaves
that it reaches. This is the only vote that the program knows. Under the hard vote a leaf has a 1 and zeros;
under the soft vote, and in boosted trees, the numbers of the library are multiplied by a power of two that
makes integers of them (`docs/PROTOCOL.md`). **No floating-point number enters the program, and no integer is
cut.**

The integers have up to 128 bits. For each tree take the largest absolute value in its leaves, and add these
over the trees. If the sum is below 2^56, every sum that a run makes fits in 64 bits, and the oracle `branch`
computes in 64 bits; otherwise it computes in 128 bits, with the same code.

The program refuses, with a message,

- an instance where the sum just said is 2^120 or more, since a sum of a run could leave 128 bits;
- thresholds of a feature that are not in strictly increasing order: between two equal thresholds there would
  be a cell with no point. This is the only use of their values, and they are compared digit by digit;
- a threshold that no test uses;
- a list of nodes that is not a tree, leaves with different numbers of classes, a cell of the sample that does
  not exist;
- a tree with more than 32 leaves that points reach, and more than 32,767 features or thresholds of one
  feature: the searches of the oracle keep the leaves of a tree in 32 bits, and a cell in 16.

A leaf that no point reaches, because the tests above it exclude each other, is left out when the instance is
read.

## 2. Deciding an open leaf

An open leaf has an inner box, an outer box, and a kind: root, commitment child or renunciation child. A
commitment child also carries a counterexample. The run decides one open leaf at a time, always the newest;
its clock is the number of the nodes decided.

- **The root, or a renunciation child.** If its two boxes are equal it is closed with a reason, and nothing is
  asked. Otherwise the question is whether the outer box is a reason. If it is, the leaf is closed with a
  reason; if not, it is split with the counterexample of the oracle.
- **A commitment child.** The question is whether the inner box is a reason. If it is not, the leaf is closed
  empty; if it is, the leaf is split with the counterexample that it carries.
- **The threshold of a split.** Take the leaf of the counterexample outside the profile of the inner box, in
  the tree of least index. On the path from the root to it, the node of the split is the last one at which a
  point of the inner box arrives. Its test gives the threshold.
- **The two children.** The renunciation child has the inner box, and the part of the outer box that does not
  cross the threshold. The commitment child has the outer box, and the least box that contains the inner box
  and crosses the threshold. It is not created when the counterexample lies in its inner box.
- **The order.** With two children, the one decided first is the commitment child (`commitment`), the
  renunciation child (`renunciation`), or a drawn one (`drawn`). The draws are the numbers of the generator
  SplitMix64, one for each split with two children, and an even number gives the commitment child. The seed is
  the hash FNV-1a, on 64 bits, of the `id` of the instance. The run comes back to the other child when no leaf
  is open below the first.

A run ends when no leaf is open, or stops after as many nodes as its *budget* (the option `--budget`).

## 3. The memory

The memory is that of the paper: the counterexamples that the oracle has returned so far, and the history. It
closes leaves with no question, by two tests, and it never gives the counterexample of a split. So the nodes
of a run do not depend on it. The option `--memory off` leaves out the two tests.

1. Before the question on the inner box of a commitment child: if a counterexample of the memory lies in the
   box, the leaf is closed empty.
2. Before the question on the outer box of the root or of a renunciation child: if the profile of the box is
   inside that of a box of the history, the leaf is closed with a reason.

A long run has millions of counterexamples and of boxes, so the program does not go over all of them. Three
facts allow it.

**A counterexample is a box.** The oracle returns one leaf for each tree, and some point reaches them all. The
points that reach them are a box `C`, the intersection of the boxes of these leaves. The counterexample lies
in a box `J` when `J` meets the box of each of its leaves. These boxes meet two by two, and boxes that meet
two by two have a point in common: so the counterexample lies in `J` exactly when `C` meets `J`. The boxes of
two counterexamples have no point in common, because a point reaches one leaf in each tree. So the program
keeps the box, and by its box it knows a counterexample that comes again. No counterexample is ever forgotten.

**The maximal boxes are enough.** A box of the history that another one strictly contains lies in a maximal
one, and its profile is inside the profile of this one. So the second test, and the condition (a) of the
certificate, give over the maximal boxes of the history what they give over all.

**Watches.** Most of the boxes of the memory say no to a test, and for the same cause as at the test before.
So each of them is *on watch* at one cause of its no, and it is looked at only when this cause is not there.

- *Rows (`src/learnt.rs`).* A box is written as the row of its ends: for each feature its first cell, and the
  number of the cells after its last one. All the tests on such boxes are one question: has a row of the list
  no number above that of a given row `r`? For "does `J` lie in a box of the list" `r` is the row of `J`. For
  "does `J` meet a box of the list" `r` has, for each feature, the last cell of `J`, and the number of the
  cells after its first one: two intervals meet when each begins before the other ends. A row of the list is
  on watch at one of its numbers that are not zero, at the column `c` and the number `n`. The question on `r`
  looks at the watches of each column up to the number of `r` there. A row that has no number above those of
  `r` is on one of these watches, whichever it is on. A row that is looked at and has a number above that of
  `r` goes on watch there: it is not looked at again in this question. The row of zeros, the box of all the
  points, has no number above any: it is a flag.
- *Columns (`src/learnt.rs`).* Now and then the boxes asked one after the other are not alike, and a question on
  the counterexamples would look at a great part of their rows. So it may look at some only: from 16 to 4,096,
  fewer after a question for which they were not enough, more after one for which they were. A question can be
  left at any row, since each row is always on watch at one of its numbers. If it has no answer yet, it is
  asked of all the rows together: for a column and a number the rows with at least as much there are kept as
  bits, one for each row, and `J` meets a box of the list exactly when the union of these bits, over the
  columns and one more than the number of `r` in each, is not of all the rows. This takes the time of a
  passage over the bits, whatever the boxes are.
- *Sets (`src/bits.rs`).* A box around the sample is the set of the thresholds that it crosses, and a profile
  is a set of leaves: inclusion of boxes, or of profiles, is inclusion of sets. For the question "which sets
  of the table are inside `S`" a set is on watch at one of its numbers, and the question looks at the numbers
  of `S`: a set inside `S` is there. A set that is looked at and is not inside `S` goes on watch at one of its
  numbers that is not in `S`. For the question "is `S` inside a set of the table" a set is on watch at a
  number that it does not have, and the question looks at the numbers that `S` does not have. The empty set in
  the first question, and the set of all the numbers in the second, have no such number: they have a place of
  their own, always looked at. A set that goes out of the table stays on watch until it is met, and its place
  in the memory is given to another set only when it is on watch nowhere.

So the watches, and the columns, choose what is looked at, and never what is answered.

## 4. The history, the certificate and the exact test

A box enters the history when a leaf is closed with it, or when a commitment child with that inner box is
split. The node that decides this leaf is the one where the box is *found*.

**The certificate** is tested after every node, and costs no question. A box of the history is certified when
(a) no other box of the history strictly contains it, and (b) the outer box of no open leaf contains it.

For (a), a new box is compared with the maximal boxes of the history: if one contains it, it will never be
certified; otherwise it is maximal, and those that it contains are maximal no more.

For (b), each maximal box that is not certified *waits* for one open leaf: the oldest of those whose outer
boxes contain it. As long as this leaf is open, (b) does not hold. The run decides the newest open leaf, so
when it comes to this one no newer leaf is open; the older ones do not contain the box. So (b) can only fail
for a child of the leaf just decided. If no child has an outer box that contains the box, the box is certified
at this node. If one does, the box waits for it; if both do, it waits for the child that is not decided first,
which is the older one from now on. A box that enters the history is in the outer box of the leaf that is
being decided, and it waits for this leaf or for an older one. So every node tests only the boxes that wait
for its leaf, and the certificates come at the nodes of the definition.

**The exact test, after a run that stops.** The boxes that a stopped run holds with no certificate are
reasons, and the run does not know which of them are maximal. After the stop, and apart from the run, the
program tests them. A reason is maximal exactly when none of its extensions by one cell is a reason. The
extensions are taken feature by feature, the lower end before the upper one, up to the first that is a reason.
One question is counted for each extension taken, apart from the questions of the run.

*Only the cells added are asked about.* The box `R` is a reason, so a point of another class in an extension
of `R` is one of the points that the extension adds, those with the added cell. The question on these is a
question on a box that does not hold the sample. The oracle answers it all the same: it uses the class of the
sample, not the sample.

*The counterexamples that are known answer first.* Let `C` be the box of one of them. It does not meet `R`. It
has a point among those that an extension adds exactly when it misses `R` at this end alone, and by one cell:
on the other features it meets `R`, and on this one it lies beyond the end and has the added cell. So one
passage over the boxes `C`, with a bit for each, says for all the extensions of `R` whether one of them lies
there. A counterexample that the oracle returns during the test of `R` lies in one extension of `R` and in no
other, so it is of use only for the boxes that follow. None of this changes the answers, nor the number of the
questions, because an extension counts as one question whoever answers it.

## 5. The oracle

A question is a box `J`. The answer is that all its points have the class of the sample, so that `J` is a
reason if it holds the sample; or a counterexample that lies in `J`, one leaf for each tree. There are two
oracles. Both always answer, and their answer is a function of the box.

- `enumerate` goes through the cell vectors of the box, in lexicographic order, the last feature fastest, and
  returns the leaves of the first one of another class. It serves the small instances.
- `branch` decides the programs of the paper, one for each class, by branch and bound. It serves the runs of
  the paper.

**5.1 The search of a class.** Let `c*` be the class of the sample and `c` another one; the classes are taken
in their order. The *advantage* of `c` in a leaf is its integer minus that of `c*`. The class beats that of
the sample on some leaves, one for each tree, if their advantages add up to more than 0, or to 0 when `c <
c*`: this is the rule of ties. A point is a *solution* if `c` beats `c*` on the leaves that it reaches.

A *state* of the search is a box `B`; the first one is `J`. Let `a+` and `a-` be the sums, over the trees, of
the largest and of the smallest advantage of a leaf that `B` reaches.

1. If `c` does not win with `a+`, no point of `B` is a solution. The search finds nothing in `B`.
2. If `c` wins with `a-`, all the points of `B` are solutions. The search ends with the least cell vector of
   `B`, and the oracle returns the leaves that this reaches.
3. Otherwise some tree has two leaves with different advantages that `B` reaches. The search takes one with
   the fewest leaves reached, the first of them. For each of these leaves, by decreasing advantage and then by
   index, it goes on from the intersection of `B` with the box of the leaf, up to the first in which it finds
   a solution.

In the states of 3 this tree reaches one leaf only, so the search ends. *The search from `B` finds a solution
exactly when `B` holds one:* in 1 and 2 this is clear; in 3 the boxes of the leaves cover `B`, so a solution
of `B` is in one of the states inside. Everything in the three rules is a function of `B`, and so is what the
search finds.

Only two classes count in the search of `c`. So the program makes a smaller ensemble for each class, once: a
leaf has the advantage of `c`; the trees whose leaves all have the same advantage, which rule 3 never takes,
are one tree with one leaf. The sums, the tree taken and the order of its leaves do not change
(`Model::against`).

**5.2 The help.** Most searches are short, and a few go through hundreds of thousands of states. The search of
a class stops after 100 states (the option `--limit`), and starts again from its first state with a *help*: a
test that may say of a state that it holds no solution. Such a state is left at once.

*The answer is the same.* If a state holds no solution, the search from it finds nothing, and goes on with the
next one: this is also what it does when it leaves the state at once. So, from the last states to the first,
the search with the help finds in each state what the search alone finds. All that is asked of a help is that
it is never wrong when it speaks. It may be silent at any time: the search is longer then, and ends with the
same answer. A limit on states and not on time makes a run do the same work on every machine, but no answer
depends on it.

There are three helps. Two are asked about every state: a bound better than `a+` (5.3), and what the searches
before have found (5.4). The third is a search by halves (5.5), asked about a state in which the search has
been for long.

**5.3 The better bound** (`src/multipliers.rs`). The sum `a+` takes the best leaf of each tree, although no
point may reach all these leaves. The better bound gives numbers to the cells. The paper describes it with
exact numbers; here are the integers.

Let `B` be the box of the state and `R(t)` the leaves of the tree `t` that it reaches. For a feature `f` let
`T(f)` be the trees that *take part*: those whose leaves in `R(t)` do not all have the same advantage, and
with a test on `f` that has leaves of `R(t)` on both sides. If they are two or more, each of them has a number
`mu(t, f, k)` for each cell `k` of `f` in `B`; the code calls it a multiplier. If they are fewer, the feature
has no numbers. The only condition is that on each cell `k`

    the numbers mu(t, f, k) of the trees t of T(f) add up to at least 1 - |T(f)|.

The *value* of a leaf of `R(t)` is its advantage plus, for each feature `f` where `t` takes part, the largest
`mu(t, f, k)` over the cells `k` of `f` in `B` and in the box of the leaf. The bound of `B` is

    the sum over the trees t of the largest value in R(t),
    plus the sum over the features with numbers of |T(f)| - 1.

*It is a bound.* Take a point of `B`. In each tree it reaches a leaf whose box has all its cells, so the value
of the leaf is at least its advantage plus the numbers of `t` on the cells of the point. Add this over the
trees: the values of these leaves are at least the sum of their advantages, plus for each feature the numbers
of all its trees on one cell, which are at least `1 - |T(f)|`. So the sum of the advantages is at most the
bound. If the class does not win with the bound, `B` holds no solution.

*Any numbers will do.* The proof asks nothing else of the numbers, and nothing at all of the choice of `T(f)`:
a tree may be left out of a feature, and a feature may be left out. This is the shortcut that makes a pass
cheap, because a tree with few leaves left has few tests that tell them apart. And nothing is lost on such a
feature. If no test of `t` on `f` has leaves of `R(t)` on both sides, each leaf of `R(t)` has all the cells of
`f` in `B`: otherwise two points of `B` that differ on `f` alone would reach two leaves of `R(t)`, and the
test where they part would be on `f`. So `t` can give the same on every cell, and in exact numbers a step on
`f` gives the same bound with it and without it.

*How they are made.* A *pass* makes one step on each feature that has numbers, in the order of the features.
For a tree `t` of `T(f)` and a cell `k`, let `g(t, k)` be the largest value, without the part of `f`, of a
leaf of `R(t)` whose box has the cell: what `t` can still give to a point with this cell. It is not taken
further from 0 than 2^36. Let `S(k)` be the sum of `g(t, k)` over the `n` trees of `T(f)`. The step puts

    mu(t, f, k) = floor(S(k) / n) - g(t, k).

On the cell `k` these numbers add up to `n floor(S(k) / n) - S(k)`, which is at least `1 - n`: the condition
holds, **whatever the numbers `g(t, k)` are**. In exact numbers a step never makes the bound larger, if the
numbers before it add up to 0 on each cell: the largest values of the trees of `T(f)` add up to the largest
`S(k)` after it, and to at least this before it. This way to improve a bound is known as max-sum diffusion.

*Where a pass starts.* The program keeps, for each tree, feature and leaf, the part of the feature in the
value of the leaf, as the last pass has left it, on this box or on another; at the beginning it is 0. The
first pass on a box starts from these parts, and they may be anything. At the end of the pass every feature
with numbers has had its step, and the bound is read then: it is made of numbers that satisfy the condition. A
bad start gives a larger bound, never a wrong one. Before the first pass on a box, the parts of a tree on a
feature with numbers are all moved by one number, so that the part of the first leaf reached is 0. Without
this they move away from 0 from one box to the next, slowly and with no end, and near 2^36 the bound is worth
little. With exact numbers the bound of the pass would be the same: the step on `f` takes away the part of
`f`, and with it the number that was added there, and shares out among the trees of `T(f)` what is left of the
other numbers; so at the end of the pass what is left of them adds up to 0.

*How many passes.* Each state that the rules 1 and 2 leave open, and of which nothing is known (5.4), has a
pass, and a second one if the first does not cut it. It has another one as long as the last pass has taken
from the bound more than half of what is still over the need of the class. So what is over becomes smaller by
more than a third each time, and there are fewer than 110 passes. In the search by halves (5.5) a box has
another pass as long as the last one has taken more than one part in 30.

*The integers.* The advantages are multiplied by the largest power of two, positive or negative, with which
the largest absolute values of the trees add up to less than 2^32; the result is rounded up, and so is the
need, that is, the least sum with which the class wins, 0 or 1. If the class wins on some leaves, their
advantages add up to the need or more; the rounded ones then add up to an integer that is at least the need
times the power of two, and so at least this rounded up. So a bound below the rounded need says that there is
no solution. A number `mu` is at most 2^37 from 0, a part from which a pass starts at most 2^38, and the
program refuses 2^24 pairs or more of a tree and a feature that it tests: every sum fits in 64 bits.

*Pieces.* The tests of a tree on a feature cut its cells into pieces, and the box of a leaf has whole pieces,
so `g(t, k)` is the same on a piece. The program has one number for each piece: the largest of the mean over
the cells of the piece in `B`, less `g`. This is what the value of a leaf needs. The tests compare all the
numbers with those made cell by cell from the definition.

**5.4 What is kept** (`src/learnt.rs`). The questions of a run are on boxes that lie in one another, and their
searches meet the same states. So the program keeps, for each class of the instance, two lists of boxes.

- *Boxes that hold no solution.* A box enters this list when the better bound, or the search by halves, has
  left its state; when all the leaves of rule 3 have been tried from it and nothing was found, if this took two
  states or more; when the search of a class, with the help, has found nothing in the box of the question. In
  each case it is proved that it holds no solution. A box that lies in one of these holds none either: its state
  is left at once, and if it is the box of a question the class is not searched.
- *Boxes of solutions.* When the search with the help ends with a point, or the search by halves finds one,
  all the points that reach the same leaves have the same sum of advantages, and are solutions. They are a box.
  A box that meets it holds a solution, so no help can leave its state, and none is asked about it. This saves
  work, and says nothing to the search.

Both facts are about boxes of the instance, whatever the question in which they were found. So they are true
whatever else is kept or forgotten. A list that is full forgets the boxes that have not served for the longest
time, and a box that lies in another of the first list goes out. An answer does not depend on the questions
before it, as section 2 needs: the nodes of a run would otherwise depend on its order.

**5.5 The search by halves** (`src/search/halves.rs`). On a few boxes the search with the first two helps
still goes through millions of states. Its answer depends on the order of its states, so it takes the leaves
of one tree after the other; and the better bound says of these states, one by one, that they hold no
solution, but not of the box in which they all are. The search by halves is asked only whether a state holds a
solution, so it has an order of its own: it cuts the box in two where this lowers the bound the most.

*When.* The search has visited 10,000 states inside a state (the option `--wait`), it has found nothing, and
it has leaves of rule 3 still to try: then the state is searched by halves. If the search goes on in it, this
is done again each time that the states visited inside it are four times as many. There are three outcomes.
The state holds no solution: it is left, as with the other helps. It holds one, which is kept as in 5.4: the
search goes on, since its answer is another one, the first in its order. Or the search by halves is *silent*,
and the search goes on: it may make three passes for each state visited inside the state, and they were not
enough. So the time that it takes is at most a few times that of the search.

*What the bound takes away.* Let `B` be the box after its last pass, with a bound that is `D` over the need,
and let `V(t)` be the largest value of a leaf of `R(t)`. Take a feature `f` with `T(f)` not empty, now also
with one tree alone; and let `g(t, k)` be as in 5.3, but as it is, however far from 0. The advantages of a
solution of `B` with the cell `k` add up to at most

    the bound, less the sum over the trees t of T(f) of V(t) - g(t, k), less |T(f)| - 1.

This is the proof of 5.3, with the numbers of `f` left out: in the trees of `T(f)` the leaves reached have at
most `g(t, k)`, in the others at most `V(t)`, and there are no units for `f`. So if `D` is less than what is
taken here from the bound, no solution of `B` has the cell `k`. The program takes away such cells at the two
ends of each feature. If a feature has no cell left, `B` holds no solution. If a tree reaches fewer leaves in
what is left, this is the new `B`, with new passes, and so on.

*The point.* When no tree loses a leaf, a point is tried: on each feature, the first cell on which the sum
`G(k)` of the `g(t, k)` is the largest. If it is a solution, the search by halves ends with it.

*The cuts.* Otherwise `B` is cut in two at a threshold: a cut has two sides, and they cover `B`. On each
feature with `T(f)` not empty one cut is tried, among the thresholds of the trees of `T(f)` inside `B`: that
for which the largest `G` on the worse side is the largest, the middle one if there are more. There the bound
gives as much to both sides, and each side alone may have a smaller one. A side has its passes, and loses
cells as above. If a point that is tried is a solution, the search ends. If both sides hold no solution,
neither does `B`. If one holds none, the other is the new `B`, and all starts again from it. If both sides
stay open at every cut, the search goes on in the two sides of one cut, that with the largest product of what
it takes from the bound on the two sides, each plus one; and first in the side with the larger bound.

*It is never wrong, and it ends.* A box is left only where it is proved that it holds no solution, and a point
is given only if the class wins on its leaves, with the integers of the instance. Each side of a cut is a
smaller box. If the scale of 5.3 has rounded the integers, a box may be open and have no cut, because the
leaves of its trees differ only by what was rounded: there the search by halves is silent.

The numbers 10,000, three, four and 30 were chosen for the time only, on the longest questions of the runs on
the dataset `factors`. One of these goes from hours to two seconds.

**5.6 The sums by differences** (`src/search.rs`). A state has the ends of its box; for each tree the leaves
that it reaches, as the bits of a word, and their number; and the sums `a+` and `a-`. The leaves of a tree are
in the order in which rule 3 tries them, so the first bit of a word is the leaf with the largest advantage,
and the last bit that with the smallest.

The box of a new state is that of the state before, but for some ends. A leaf that met the box before meets
the new one if it meets it on the features whose ends have moved: so for each such end the program takes out
of the words the leaves that lie wholly beyond it, which a table has for each value of the end. In the tree of
rule 3 only the leaf taken is left: the box of another leaf of the tree has no point in common with it, so on
some feature it lies beyond an end, and this end has moved, because the leaf met the box before. The numbers
of the leaves and the largest and the smallest advantage change only in the trees whose words have changed.
The program subtracts what these gave and adds what they give now. The sums are sums of integers that fit, so
they are exactly those of the new box.

The features are kept in the order of their numbers of thresholds, those with more first. This is the order of
the ends in a row, and nothing depends on it.

## 6. The line of a run

A run is written as one JSON object on one line. It is a function of the instance and of the options, so two
runs give the same bytes, on every machine. Its fields, in this order:

| Field | |
|---|---|
| `instance` | the `id` of the instance |
| `order`, `oracle`, `memory`, `budget` | the options of the run |
| `seed` | with the order `drawn` only: the seed, in hexadecimal digits |
| `M` | the number of the thresholds |
| `ended` | whether the run ended, with no leaf open |
| `nodes` | the nodes decided |
| `questions` | the questions put to the oracle, those that the memory spared not counted |
| `closed_with_reason` | the leaves closed with a reason |
| `maximal` | the maximal boxes of the history, in the order in which they were found |
| `progress` | if the run did not end: after 1, 2, 5, 10, 20, 50, ... nodes, the triple of the nodes, the maximal boxes of the history at that moment, and those certified |
| `exact_questions` | if the run did not end: the questions of the exact test |

A member of `maximal` has `box`, the interval of cells of each feature; the nodes at which the box was
`found`, at which a leaf was last `closed` with it, and at which it was `certified`, the last two `null` if
this did not happen; and, if the box has no certificate, `exact`: whether it is a maximal reason, by the exact
test.

So the maximal reasons that a run has found within `n` nodes are the boxes found by the node `n` that are
certified or have `exact` true. The first `n` nodes of a run are those of a run stopped after `n`.

With `--times FILE` the seconds of each run go to another file, those of the exact test apart, with the number
of the questions whose search went past the limit of 5.2. With `--trace FILE` the program writes a line for
each node decided: its kind, its two boxes, whether the oracle was asked, the rule and, at a split, the leaves
of the counterexample, the feature and the number of the threshold, and whether the commitment child was
created.

## 7. What every run checks

A run stops with an error, and writes no line, if one of these fails.

- An answer of the oracle is a counterexample in the box asked: one leaf for each tree, that a point of the
  box reaches together, and their vote is not the class of the sample. This holds in the exact test too.
- A child has less space than its parent, and is a corridor around the sample.
- A certificate, once given, stays.
- At the end the certified boxes are the maximal boxes of the history. In a run that stops they are among
  these.
- With the commitment child decided first and `M >= 1`: the first leaf closed with a reason gives the first
  certificate, within `2M` nodes and `2M - 1` questions; and a box is certified at a node that closes a leaf
  with it, at most `2M - 2` nodes after it was found.

That a box *is* a reason rests on the oracle alone. The tests compare the oracle with an enumeration, and
`scripts/second_solver.py` puts the same questions to another solver.

## 8. A run that is followed, and the page

A run can be asked for one node at a time, and can tell what each node changes in the maximal boxes of the
history:

- a box is *found*, and no box of the history contains it;
- a box is *replaced*: a larger one is found;
- a box is *certified*.

A box that is found inside another one is not told. So after every node the boxes found and not replaced are the
maximal boxes of the history, and at the end, or at a stop, they are the boxes of the line, with the same nodes.
The line does not change if the run is followed.

The page of `web/` is made of this. `web/src/lib.rs` compiles the program to WebAssembly, with the few functions
that the page calls. `web/worker.js` runs it outside the thread of the page, some nodes at a time. `web/page.js`
keeps each box with the nodes at which it was found, certified and replaced, and from these it shows what the run
knew after any number of nodes. It numbers the boxes as it hears of them.

The program hears a stop between two nodes. A question to the oracle can take much longer than the others, so the
page closes the worker if a stop is not heard within a second. The run is then the one that stops after the last
node that the page was told, and the page makes it again, up to there, if its line is asked for.

The page rounds the values that it writes, to the fewest decimals that change them by less than two millionths, or
two parts in a million above 1. It gives more where two thresholds would read the same, or where the sample would
read on the wrong side of one. The instances of boosted trees, whose `vote` is `boosted`, have the largest 32-bit
number below each threshold of the library (`docs/PROTOCOL.md`): there the page writes the threshold of the
library, with "below" in the place of "at most". The program knows nothing of this: it computes on cells.
