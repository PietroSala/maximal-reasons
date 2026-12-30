# The maximal reasons of tree ensembles

**Pietro Sala** — Version 1.6 · 2026-12-30

The program, the data and the scripts of the paper

> *Enumerating the Maximal Reasons of Tree Ensembles: Complexity and an Anytime Tableau.*
> Daniel Amadori, Matteo Baldi, Pietro Sala, Emma Maria Sole Tosato, Nicolò Zerman. Manuscript, December 2026.

A random forest, or an ensemble of boosted trees, gives a class to each input. A *reason* for the class of an
input is a box around it, that is, an interval of values for each feature, in which every point has the same
class. A reason is *maximal* if no larger box is a reason. The program enumerates the maximal reasons of an
input one after the other, with the tableau of the paper. It can be stopped at any time: each maximal reason
comes with a certificate, so those certified before the stop are maximal reasons whatever comes after.

With this repository you can

- run the program on the instances of the paper, or on yours, from a terminal or in a page of the browser;
- make any run of the paper again and get the same line, byte for byte;
- make every number, table and figure of the section on the experiments, without the runs or from runs made
  again;
- check the runs with code that is not the program's.

## What is here

| | |
|---|---|
| `src/` | the program, in Rust, with no dependency |
| `web/` | the page that runs the program in the browser |
| `train/` | the page that trains an ensemble on a dataset of yours, for the page of `web/` |
| `ensembles/` | the 891 ensembles of the paper, each with its twenty samples |
| `small/` | 5,429 small instances with all their maximal reasons |
| `record/` | one row for each run of the paper, and one for each run put to another solver |
| `scripts/` | what makes the runs, checks them, and makes the numbers of the paper, in Python |
| `tests/` | the tests |
| `docs/SPEC.md` | what the program computes, and why its shortcuts change no answer |
| `docs/PROTOCOL.md` | the experiments of the paper: the ensembles, the samples, the runs, the checks |
| `docs/DATASETS.md` | where the rows of the datasets come from, under which terms, and which published papers with tree ensembles use them |
| `LICENSE` | the licence of all the rest |

## What you need

- For the program, Rust. The runs were made with Rust 1.99.0. Nothing is downloaded to build it.
- For the scripts, Python 3.13 with NumPy 2.3.5, and Matplotlib 3.11.0 for the figures. The tests of the
  program call `python3` too, and need neither of the two.
- For the pages, a browser. The one that trains takes its libraries from the network.
- To put the runs to another solver, also python-sat 1.9.dev27 and SciPy 1.18.1.
- To train the ensembles again, also scikit-learn 1.5.2 and XGBoost 3.5.0. Other versions may give other
  trees.

These are the versions that we used. All the commands below start from the folder of the repository.

## A first run

    cargo build --release
    target/release/maximal-reasons small/instances/fixed.jsonl

The program writes one line for each instance of the file. The first instance is the running example of the
paper, and its line, cut here in four, is

    {"instance":"running-example-z0","order":"commitment","oracle":"enumerate","memory":true,"budget":100000,
     "M":4,"ended":true,"nodes":6,"questions":5,"closed_with_reason":2,"maximal":[
     {"box":[[0,1],[1,1]],"found":2,"closed":5,"certified":5},
     {"box":[[0,0],[0,2]],"found":6,"closed":6,"certified":6}]}

The run ended, after six nodes and five questions to the oracle, and the sample has two maximal reasons. A box
has an interval of cells for each feature, and the cell `k` lies between the thresholds number `k` and `k+1`.
Here the thresholds are 2.5 and 4 on the first feature, 1 and 2 on the second. So the first box says that the
first feature is at most 4, and that the second is above 1 and at most 2. It was found at the second node and
certified at the fifth. The run of this example that the paper follows step by step decides the other child of the
root first, as `--order renunciation` does: there too it takes six nodes and five questions, and the two maximal
reasons are found at the nodes 2 and 3 and certified at the nodes 3 and 6.

For an instance of the paper, here the sample 1 of the forest of iris with depth 3 and 20 trees, under the
hard vote:

    python3 scripts/ensembles.py iris.hard.3.20 1 > iris.jsonl
    target/release/maximal-reasons --oracle branch --budget 1000000 iris.jsonl

`python3 scripts/ensembles.py` gives the names of all the ensembles. The oracle `enumerate`, which the program
takes if nothing is said, goes through the cells of a box and is for small instances; `branch` is that of the
runs of the paper. `target/release/maximal-reasons --help` has the other options. `docs/SPEC.md` says how an
instance is written, in section 1, and what the line of a run holds, in section 6. An ensemble of yours, with
a sample, is an instance once it is written in that way: any list of trees with integers in the leaves.

## In the browser

The playground of the paper is the page https://pietrosala.github.io/maximal-reasons/web/. It has the 891 ensembles
of the paper, each with its twenty samples, and takes one of yours too: the next section says how. It runs the
program on your computer and sends nothing. To have it from your copy of the repository, with nothing to compile:

    python3 -m http.server

and then http://localhost:8000/web/. The server only gives the page the files of the repository, and any server of
files will do.

Choose a dataset, one of its ensembles, one of the twenty samples and the number of nodes after which the run
stops. The maximal reasons come as the run certifies them. They are drawn with an axis for each feature, or in
the plane if you leave two features only: at the start all of them are shown. A table has the interval of each
feature and the nodes at which the reason was found and certified. A cursor takes the run back to what it knew
after any number of nodes, which is what an earlier stop would have given. Below are the trees, with what each
says of the sample and the leaves that the points of a reason reach.

The run is that of the command line: the line that the page saves is the same, byte for byte. It takes longer, up
to 1.6 times on the runs that we timed. Now and then a question to the oracle is long: the page says so, and the run
can be stopped there too.

`web/maximal_reasons.wasm` is the program compiled to WebAssembly. To make it again, with the same bytes if the
version of Rust is the same:

    rustup target add wasm32-unknown-unknown
    cargo build --release --target wasm32-unknown-unknown -p maximal-reasons-web
    cp target/wasm32-unknown-unknown/release/maximal_reasons_web.wasm web/maximal_reasons.wasm

## An ensemble of yours

**To train it in the browser**, open the page https://pietrosala.github.io/maximal-reasons/train/, or
http://localhost:8000/train/ with the same server. It trains an ensemble on your dataset and makes the file that the
playground opens. Nothing is installed, and the dataset is not sent: scikit-learn 1.8.0 and XGBoost 2.1.4 run in the
browser, compiled to WebAssembly by the Pyodide project. The browser takes them from `cdn.jsdelivr.net`, about 29 MB,
and keeps them.

1. Open a CSV file, with a row for each sample. The page finds the separator, the decimal sign and the names of
   the columns, and shows what it leaves out and why: a row with a missing value or with too many fields, a
   column of text, one that only counts the rows. If it is wrong on how the file is written, you can say it; and
   you can take the features that you want, among the columns of numbers.
2. Say which column has the class, and which rows are the test part: drawn at random, with a percentage and a
   seed, or chosen by you.
3. Choose the ensemble: a random forest under the hard or under the soft vote, or boosted trees; the depth, up
   to 5; the trees, or the rounds; and the options of the library.
4. Train it. The page shows how often it is right on the test part, and on which classes it is wrong. Tick the
   rows to explain, and save the file, or open it at once in the playground.

Each line of the file is an instance (`docs/SPEC.md`, section 1): the ensemble, with one of the rows ticked. The
key `trained` says how it was trained. Under the soft vote the integers of a leaf are units of 10^-12 of a vote,
and in boosted trees units of 10^-9 of the numbers of XGBoost: `train/train.py` says how they are made. Near a tie
the library, which rounds its sums, may give another class than these integers: the page counts where it does,
among the rows and among points placed on the thresholds and just beside them.

The same choices give the same file in every browser. Outside the browser, or with other versions of the
libraries, some tests of the trees may be others: so the ensembles of the paper are those of `ensembles/`, and
not those that this page trains with the same choices.

**If you have trained it in Python**, the functions of `train/train.py` write it as instances, one line for each
sample. From the folder of the repository:

    import json, sys
    sys.path.insert(0, "train")
    from train import cells_of, exact, instance_of, of_boosted, of_forest

    def lines(ensemble, kind, points):
        boosted = kind == "boosted"
        trees = of_boosted(ensemble, len(ensemble.classes_)) if boosted else of_forest(ensemble, kind)
        thresholds, trees = instance_of(trees, points.shape[1])
        model = {"thresholds": [[exact(t) for t in values] for values in thresholds], "trees": trees}
        for k, cells in enumerate(cells_of(thresholds, points).tolist(), 1):
            yield json.dumps({"id": f"mine-{k}", **model, "cells": cells}) + "\n"

    with open("mine.jsonl", "w") as file:
        file.writelines(lines(forest, "soft", samples))

Here `forest` is a `RandomForestClassifier` that has been trained, and the kind is `"hard"` or `"soft"`, for the vote
that you want; for an `XGBClassifier` it is `"boosted"`. `samples` is a NumPy array with a row for each sample. In
the playground, open the file under "An ensemble of yours". We tried this with scikit-learn 1.5.2 and XGBoost 3.5.0. A
tree can have at most 32 leaves that points reach: up to depth 5 it never has more.

**Any other ensemble of trees** can be written by hand or by a script of yours, as `docs/SPEC.md` says in section 1:
the thresholds of each feature, the trees, with integers in their leaves, and the cells of the sample.

## The experiments of the paper

    cargo build --release
    python3 scripts/run.py --samples K
    python3 scripts/check.py
    python3 scripts/paper.py

K is the number of the samples of the section: 15.

The second command makes the runs in the folder `runs/`: the 891 ensembles with their first sample, then with
the second, and so on up to K, each run up to 10,000,000 nodes. It can be stopped at any time and started
again. The third one requires that each line be the one of the paper, byte for byte, and checks what the lines
say against the theory. The last one writes in `paper/` every number, the tables and the figures. It takes
them from the record of the runs of the paper, so **it needs no run**; with `--from runs` it takes them from
the runs of `runs/`.

**A part of the runs.** All of them take days of a processor and gigabytes of the disk, and some need more
than 10 GB of memory. With names of ensembles or of datasets, and with fewer nodes, the same commands take a
minute or less:

    python3 scripts/run.py --samples 2 --only iris lupus --budget 100000
    python3 scripts/check.py

Where the record has the run of an instance with another budget, the check compares what the two runs certify
within each number of nodes, up to where both go.

**The three orders of the search**, which the appendix compares on the first seven samples, to 1,000,000
nodes:

    python3 scripts/run.py --samples 7 --orders

**A second computation** of every number and of every cell of the tables, by other code:

    python3 scripts/paper_again.py

The numbers and the tables are the same on every machine. The two figures have the same bytes with the same
version of Matplotlib and the same fonts; with others the curves are the same, and the letters may be others.

## Checks with code that is not the program's

- `python3 scripts/second_solver.py` puts what the runs say to a SAT solver: that a maximal reason is a
  reason, that none of its extensions by one cell is one, and that the lists of the runs that end are
  complete. With `--every-box` it takes every box of every run. It reads the runs of `runs/`.
- `python3 scripts/small.py` computes the maximal reasons of the 5,429 small instances by exhaustive
  enumeration, and requires that every run of the program end with them, in the three orders and with both
  oracles.
- `scripts/train_forests.py` and `scripts/train_boosted.py` train the ensembles again, and require those of
  `ensembles/`.

Only the training needs the datasets, which are not here. They are in the archive `resources.tar.gz`, folder
`resources/datasets`, of `https://github.com/izzayacine/RFxpl`, commit `b07883d`; its SHA-256 is
`e09d49399103030fe49cb85a75d8fb189928e73fd6c0bc377276c7ef2006fd3b`. With that folder at `FOLDER`:

    python3 -I scripts/train_forests.py FOLDER iris
    python3 -I scripts/train_boosted.py FOLDER iris

With no name they take all the datasets.

## The tests

| | |
|---|---|
| `cargo test` | the program: the small instances against their known answers, runs on ensembles of every dataset against a plain run written from the definitions, each shortcut against the plain way. Two minutes |
| `cargo test -- --ignored` | the longer tests: the two oracles on every question of the runs on ten forests, and longer runs on ensembles of every dataset. An hour of a processor |
| `python3 tests/planted_faults.py --first` | 144 faults planted in copies of the program, one at a time: a test must fail at each. An hour and a half of a processor |
| `python3 tests/page.py` | the page, used in a browser by Playwright 1.63.0: 33,465 runs against the command line, byte for byte, and what the page shows of fifteen runs against their traces. Five minutes for a browser |
| `python3 tests/own.py` | the page that trains, used in a browser by Playwright: files written in many ways and with mistakes, 27 ensembles trained, and each line of their files read again from the definitions. Half a minute for a browser |
| `python3 tests/second_solver.py` | the script that puts the runs to another solver, against known answers, and 18 faults planted in it. Three minutes |
| `python3 tests/training.py` | the scripts that train the ensembles, on small datasets drawn at random, and 15 faults planted in them. Some seconds |

## Licence and citation

What we made is under the MIT licence (`LICENSE`): the program, the scripts, the pages, the documents, the trained
ensembles, the small instances and the record of the runs.

The rows of the datasets are not ours, and keep the terms of their sources: the twenty samples of each dataset in
`ensembles/`, and `train/iris.csv`. `docs/DATASETS.md` has the source of each. Most are from the UCI Machine
Learning Repository, under CC BY 4.0. Seven are from PMLB, whose repository is under the MIT licence; we found no
stated licence of their own. We thank those who gave the datasets, and the curators of the two collections.

There is no code of others in this repository, but for what the compiler puts of the standard library of Rust (MIT
or Apache-2.0) in `web/maximal_reasons.wasm`. The scripts call NumPy, SciPy and scikit-learn (BSD), Matplotlib (a
licence of its own), XGBoost (Apache-2.0), and PySAT with CaDiCaL (MIT); the tests of the pages call Playwright
(Apache-2.0). The page that trains takes Pyodide (MPL-2.0), scikit-learn and XGBoost from the network.

If you use the program or the data, please cite the paper:

> Daniel Amadori, Matteo Baldi, Pietro Sala, Emma Maria Sole Tosato, Nicolò Zerman. *Enumerating the Maximal Reasons of Tree Ensembles:
> Complexity and an Anytime Tableau.* Manuscript, 2026.
