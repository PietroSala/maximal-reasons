# Protocol of the experiments

**Pietro Sala** — Version 1.4 · 2026-12-30

What was run for the section on the experiments of the paper, what was measured, and how it was checked. How
the program works is in `docs/SPEC.md`, and how to use the scripts is in the README.

## 1. The question and the clock

The tableau gives maximal reasons one after the other, and it can be stopped at any time. The experiments
measure how many maximal reasons a run has certified when it is stopped, how long each one waits for its
certificate, and which part of all of them it has.

The clock is the number of the nodes decided. It is exact, and it is the same on every machine: no number of
the section is a time, but for the hours and the memory that the runs took. A run stops after a number of
nodes, its *budget*, if it has not ended before.

## 2. The datasets

The datasets are those distributed with a published explainer of random forests: the archive
`resources.tar.gz`, folder `resources/datasets`, of `https://github.com/izzayacine/RFxpl` at the commit
`b07883d`; its SHA-256 is `e09d49399103030fe49cb85a75d8fb189928e73fd6c0bc377276c7ef2006fd3b`. They are not in
this repository, and only the training needs them. Their sources, their terms, and a published paper with tree
ensembles that uses each of them are in `docs/DATASETS.md`.

Of its 54 datasets we take those in which every feature has more than two distinct values, and one when two
files hold the same data (pima and diabetes, wine-recognition and wine-recog, wdbc and
breast-cancer-wisconsin). That leaves 33:

- 3 to 10 features (13): appendicitis, banknote, bupa, glass, glass2, haberman, iris, lupus, magic,
  new-thyroid, phoneme, pima, shuttle;
- 11 to 20 features (8): letter, pendigits, ring, twonorm, vehicle, wine-quality-red, wine-quality-white,
  wine-recognition;
- 21 to 60 features (9): sonar, spambase, spectf, texture, waveform-21, waveform-40, wdbc, wpbc, zernike;
- 64 to 216 features (3): factors, fourier, karhunen.

Two of them are related: 161 of the 163 rows of glass2 have the features of a row of glass, with other labels.
A class with fewer than five rows is dropped. The classes are in increasing order, as numbers when all of them
are numbers and as text otherwise.

The training part is 70% of the rows, stratified by class. One seed, 20261231, fixes the split, the ensembles
and the samples.

## 3. The ensembles

Each dataset has 27 ensembles, 891 in all: three kinds, three depths, three sizes. An ensemble is named
`dataset.kind.depth.size`, as in `iris.soft.4.50`. The parameters of the libraries that are not said here are
as they are given; nothing was tuned.

- `hard` and `soft`: the random forests of scikit-learn 1.5.2, of depth 3, 4 and 5, with 20, 50 and 100 trees.
  The two kinds are the same forests, read with the hard and with the soft vote. Under the hard vote a leaf
  votes for its most frequent class, the first one in a tie.
- `boosted`: the boosted trees of XGBoost 3.5.0, of the same depths, with 20, 50 and 100 rounds, on one
  thread. A round adds one tree with two classes, and one for each class with more.

The three sizes of a dataset, a kind and a depth are nested: the first 20 trees, or rounds, of the ensemble of
50 are the ensemble of 20, and so on. `ensembles/descriptions.jsonl` has a line for each ensemble: its
dataset, its rows, features and classes, its trees, thresholds and leaves, and on how many rows of the test
part it gives the right class.

**An instance is the function that the library computes,** with no number rounded.

- *Thresholds.* Both libraries read a feature as a 32-bit number. scikit-learn compares it with a 64-bit
  threshold, "at most": the instance has the largest 32-bit number that does not exceed it. XGBoost asks
  "below" a 32-bit threshold: the instance has the largest 32-bit number below it. On a 32-bit input the tests
  are the same. Two thresholds of a forest with no 32-bit number between them are one test and become one:
  there are 559 such cases, in 109 of the 297 forests. So every cell of an instance holds an input.
- *Leaves.* Under the soft vote a leaf of scikit-learn holds the fraction of each class, a 64-bit number, that
  is, an integer over a power of two. All the fractions of a forest are multiplied by the least power of two,
  from 2^56 to 2^68, that makes integers of them. The leaves of XGBoost hold 32-bit numbers, and so do the
  numbers at the start, one for each class, which the instance has as one more tree with one leaf; the power
  of two goes from 2^29 to 2^51. A leaf of XGBoost holds its number for the class of its tree and 0 for the
  others. With two classes the library has one score, that of the second class, and takes this class if it is
  above 0: the first class has 0.
- *The class of a point* is that of the exact sums, the first one in a tie. The libraries add in floating
  point, so near a tie `predict` may give another class.

The training scripts compare each ensemble with the library, on all the rows of the dataset and on probe
points: at every threshold, just below it and just above it. A point must reach the leaf of the library in
each tree, and the leaf must hold its numbers. Where the class of the exact sums is not that of `predict`, the
two sums must be closer than what the library can lose by its rounding, a bound that is known before looking.
The classes are the same on all the 5,940 samples, for the soft vote and for the boosted trees; on the 455,832
rows of the test parts, counted over the 297 forests, and on 3,373,740 probe points but two, where the exact
sums of two classes are equal; and on the 1,519,137 rows and the 3,329,025 probe points of the boosted trees.

## 4. The samples

A dataset has twenty samples, the same for its 27 ensembles: the first twenty rows of a permutation of its
test part, drawn with the seed. An instance is an ensemble and one of these samples. Its `id`, which is in the
line of a run, says the dataset, the depth if it is not 3, the size and the number of the sample, as
`iris-50-01` and `iris-4-50-01`. It does not say the kind, so the rows of the record name the ensemble and the
sample. The seed of the order `drawn` comes from the `id`: it is the same for the three kinds.

Two rows can fall in the same cells of an ensemble. The samples of the 297 forests are 5,916 distinct inputs
out of 5,940, and those of the 297 boosted ensembles 5,836. Under the hard vote the class of a sample is that
of the hard vote: for 304 of the 5,940 it is not the class that `predict` gives, which is that of the soft
vote.

## 5. The runs

All the runs have the oracle `branch`, with its limit of 100 states and its wait of 10,000, and the memory on.

- **The commitment child first**, to 10,000,000 nodes, sample by sample: the first sample of the 891
  ensembles, then the second, and so on. Each instance is run once: a run passes through the shorter runs of
  the same instance, so one run says what every earlier stop would have given.
- **The two other orders**, the renunciation child first and a drawn child first, to 1,000,000 nodes, on the
  first seven samples: the appendix compares them.

The section takes the samples whose runs are complete for all the 891 ensembles. No instance was left out.

The samples to 10,000,000 nodes are the first fifteen: 13,365 instances.

The runs were made on a laptop, several at the same time, with Rust 1.99.0 and Python 3.13. They were not made
in one go, and an instance that ended within a budget was not run again with a larger one. So the record has
runs with three budgets, 100,000, 1,000,000 and 10,000,000 nodes: the budget of a run is in its line and in
its row of the record. Those with the budget 100,000, of 2,251 instances in the three orders, have no time
there.

The runs were made by earlier versions of the program, and this one gives the same bytes: it was tried on all
the runs with the budget 100,000, and on 320 of the others, drawn at random.

`record/runs.jsonl.gz` has a row for each run: the instance, the order and the budget; whether the run ended;
its counts; the number of its maximal reasons within 1, ... 10,000,000 nodes, at twenty numbers for each power
of ten; and the SHA-256 of its line. The lines themselves take tens of gigabytes, so they are not here:
`scripts/run.py` makes them again.

## 6. What is measured

A maximal reason is *found at* the node where it enters the history, and *certified at* the node after which
the certificate holds. The difference is its *delay*. All this is read off the line of the run
(`docs/SPEC.md`, section 6).

- The maximal reasons certified within `n` nodes: medians and percentiles over the instances. A run that has
  ended keeps its last count.
- The runs that end, and the size of their complete lists.
- The node of the first certificate, against the bound of the paper, `2M` nodes; the delays, against `2M - 2`.
- For the runs that end after at least 1,000 nodes: the part of all the maximal reasons that is certified
  after a given part of the nodes.
- For the runs that stop: what they hold with no certificate, and whether the exact test calls it maximal; the
  longest stretch of nodes with no new maximal reason; whether they certify one in their last tenth.
- For the three orders, on the same instances: what is found and what is certified.

`scripts/paper.py` makes from the rows every number, table and figure of the section, and says if a sentence
of the paper does not hold on them. `scripts/paper_again.py` computes the numbers and the tables a second
time, with other code.

## 7. The checks

**During a run** the program checks the answers of the oracle, the certificates, and the two propositions on
the commitment child (`docs/SPEC.md`, section 7). It stops at the first check that fails. None did.

**On the lines**, `scripts/check.py`: the bytes, against the record; the shape of the lines, read by code that
is not the program's; the two bounds; the three orders, which must decide as many nodes and find the same
maximal reasons if they end; and a run inside a longer one.

**With another solver**, `scripts/second_solver.py`, which shares no code with the program. It asks CaDiCaL
1.9.5, through PySAT, whether a box holds a point of another class: the programs of the paper, with a variable
for each threshold and one for each leaf. A point that the solver returns is walked through the trees.

- Under the hard vote the row of the class is a set of clauses. Under the soft vote and in boosted trees its
  integers are too large. The script keeps the row beside the solver, with exact integers, and gives the
  solver a clause whenever the leaves left to the trees cannot reach the sum.
- When a class keeps the solver busy for more than a fixed amount of work, it leaves the solver. Its questions
  on the instance are decided by a bound in exact integers, whose coefficients come from a linear program
  solved in floating point and are then rounded, and by dividing the box.

Of a run it takes twenty of the maximal reasons certified, drawn at random, or all of them if they are fewer
or if the run ends within 1,000,000 nodes. Each must be a reason, and each of its extensions by one cell must
hold a point of another class. If the run ends within 1,000,000 nodes, its list must be complete: there must
be no box around the sample, in no box of the list, that a critical-box argument makes a reason.
`record/independent.jsonl.gz` has a row for each run checked. No fault was found.

With `--every-box` the script takes every box of the lines, in the three orders, and also those that a run
holds and calls not maximal. This was done for the runs to 100,000 nodes of 6,300 instances: all the samples,
with the forests of depth 3 under the hard vote and the boosted trees of depth 3; and on the datasets with at
most ten features also with the forests of depth 4 and 5 under the hard vote, and of depth 3 under the soft
vote. The runs call 7,136,879 boxes maximal reasons, and each is one: none of their 96,815,806 extensions is a
reason. The 2,251 complete lists are complete. The 7,900,992 boxes called not maximal are not. The 15,355,226
points of another class met on the way were given to the ensembles of the libraries, at the two ends of their
cells: the classes are the same, but at 22 inputs, where the exact sums of two classes of a boosted ensemble
differ by less than a millionth and `predict` rounds.

**On instances with a known answer**, `scripts/small.py`. The 5,429 instances of `small/` have few thresholds.
Their maximal reasons come from an exhaustive enumeration, and every run must end with them. Their families
are `fixed` (23), made by hand for the corners of the definitions; `g1` (4,000), `g2-proper` (1,000) and
`g3-tiny` (376), drawn at random; and `stumps` (30), whose maximal reasons are as many as a binomial
coefficient says.

**The program itself**: `cargo test`, and the faults of `tests/planted_faults.py`. The README has them.

## 8. How the choices were made

- A pilot with other forests, trained with the seed 0, fixed the sizes and the first budget, 100,000 nodes,
  before the runs.
- The first runs had the thirteen datasets with at most ten features, depth 3 and the hard vote, in the three
  orders. One thing was then changed at a time: the depth, the datasets with more features, the soft vote, the
  boosted trees. The rule for the datasets is always the same, but for the bound on the features.
- The commitment child first gave the most certificates in each of these, so the longer runs have this order.
  The two others went on to 1,000,000 nodes on the first seven samples, for the comparison.
- The runs were then made longer, to 1,000,000 and to 10,000,000 nodes, and the table was completed: every
  depth with every kind. Most of the longer runs still do not end, so the section asks what a run has when it
  stops.
- The limit of 100 states of the oracle was chosen on a pilot, for the time only. No answer depends on it.
- The search by halves (`docs/SPEC.md`, section 5.5) entered the program when half of the longer runs had been
  made, because one question of a run on the dataset `factors` had taken more than six hours. It changes no
  answer, so no line of a run: 318 of the runs made before, 159 of them of 10,000,000 nodes, were made again
  with it, and their lines are the same but for the times. Among them are the nine in which the oracle had taken
  the longest.
- No dataset, ensemble, sample or run was dropped at any point.
