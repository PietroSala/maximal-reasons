#!/usr/bin/env python3
"""Train the random forests of the paper again, and compare them with those of ensembles/.

    python3 -I scripts/train_forests.py FOLDER                 all the forests
    python3 -I scripts/train_forests.py FOLDER iris letter      those of some datasets
    python3 -I scripts/train_forests.py FOLDER --write OUT      write them in OUT in the place of comparing

The runs do not need this script: the ensembles are in the repository. FOLDER holds the datasets, one CSV
file at FOLDER/<name>/<name>.csv for each: a header, then one row for each sample, the features first and the
label last; the README says where they come from. They are files from outside: -I keeps their folder, and the
current one, out of the places from which Python loads code.

For each dataset, each depth and each size the script trains one forest, and makes of it two ensembles, one
for each vote, each with its twenty samples and its line of ensembles/descriptions.jsonl. What is fixed:

* a class with fewer than five rows is dropped; the classes are the labels left, in increasing order (as
  numbers if all of them are numbers, as text otherwise);
* 70% of the rows are for training, stratified, with the seed 20261231;
* a forest of scikit-learn has depth 3, 4 or 5 and 20, 50 or 100 trees, with the same seed; its other
  parameters are as they are given;
* the samples are twenty rows of the test part: the first twenty of a permutation drawn with the same seed.

scikit-learn reads a feature as a 32-bit number and compares it with a 64-bit threshold, going left when the
feature is at most the threshold. An ensemble of this repository is the function that the library computes, on
the inputs that it reads: a threshold is written as the largest 32-bit number that does not exceed it. For a
32-bit input the test is the same. Two thresholds of a feature that no 32-bit number separates are one test
for the library, and here they become one threshold; so every cell holds an input of the forest. A threshold
and the value of a sample are written with all their decimals, and the cell of a sample on a feature is the
number of the thresholds below its value.

Under the hard vote a leaf votes for its most frequent class, the first one in a tie: it holds 1 for this
class and 0 for the others. Under the soft vote it holds the fractions of its classes, the 64-bit numbers of
the library, written exactly as integers: each fraction times a power of two that makes integers of all the
fractions of the nodes of the forest, the least one (`scale_bits` in the descriptions). In both the class of a
point is the first class with the greatest sum.

Before it goes on, the script walks the trees that it has written and requires, in every tree, the leaf that
the library reaches: on every row of the dataset, and on probe points, whose features take the 32-bit values
at, just below and just above each threshold. On the probe points and on the test part it also requires that
the votes of the trees of the library give the classes of the hard vote. The library adds the fractions of the
soft vote in floating point, in the order of the trees: the script computes that again, requires the class
that `predict` gives, and counts where it is not the class of the exact sums, among the samples, the test part
and the probe points (`other_class_than_predict`). There the exact sums of the two classes must differ by less
than n^2 / 2^51 for n trees, a bound on what the floating-point sums can lose that is known before looking.

Three more facts go into the descriptions. The samples are rows, and two rows can fall in the same cells:
`distinct_inputs` counts the cell vectors of the twenty samples. The three forests of a dataset and a depth
have the same seed, and the smaller is the beginning of the larger: `first_trees_are_the_forest_of`. The class
that `predict` gives to a sample is that of the soft vote: `sample_classes_predict`.

The ensembles are the same with the same versions of scikit-learn and of numpy on the same kind of machine
(docs/PROTOCOL.md says which they were).
"""
import argparse
import csv
import decimal
import fractions
import gzip
import hashlib
import json
import os
import sys

import numpy
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I leaves this folder out
import ensembles  # noqa: E402
from ensembles import SAMPLES, SIZES  # noqa: E402

SEED = 20261231
FEWEST_ROWS = 5
DEPTHS = (3, 4, 5)


# ---- a dataset

def exact(x):
    """A binary floating-point number with all its decimals."""
    return "0" if float(x) == 0 else format(decimal.Decimal(float(x)), "f")


def read(folder, name):
    """The rows of a dataset: the features as 64-bit numbers, the labels as text."""
    with open(os.path.join(folder, name, name + ".csv"), "rb") as f:
        content = f.read()
    rows = [row for row in csv.reader(content.decode().splitlines()) if row][1:]
    features = numpy.array([[float(v) for v in row[:-1]] for row in rows], dtype=numpy.float64)
    if not numpy.isfinite(features).all():
        sys.exit(f"{name}: a feature that is not a finite number")
    return features, [row[-1].strip() for row in rows], hashlib.sha256(content).hexdigest()


def classes_of(labels):
    """The labels with at least five rows, in increasing order, and the labels dropped."""
    count = {}
    for label in labels:
        count[label] = count.get(label, 0) + 1
    try:
        order = sorted(count, key=float)
        assert len({float(label) for label in count}) == len(count)
    except ValueError:
        order = sorted(count)
    kept = [label for label in order if count[label] >= FEWEST_ROWS]
    return kept, [label for label in order if count[label] < FEWEST_ROWS]


class Dataset:
    """A dataset as the protocol takes it, whatever is trained on it: the rows kept (x), those for training
    and those of the test part, and the places in the test part of the rows that are the samples (drawn)."""

    def __init__(self, folder, name):
        features, labels, digest = read(folder, name)
        self.name, (self.classes, dropped) = name, classes_of(labels)
        rows = [i for i, label in enumerate(labels) if label in self.classes]
        self.x = features[rows]
        y = numpy.array([self.classes.index(labels[i]) for i in rows])
        _, self.row_test, self.x_train, self.x_test, self.y_train, self.y_test = train_test_split(
            numpy.array(rows), self.x, y, test_size=0.3, random_state=SEED, stratify=y)
        self.drawn = numpy.random.RandomState(SEED).permutation(len(self.x_test))[:SAMPLES]
        if len(self.drawn) != SAMPLES or len(set(self.y_train)) != len(self.classes):
            sys.exit(f"{name}: too few rows in the test part, or a class with no row for training")
        # what the descriptions say of the dataset
        self.said = {
            "csv_sha256": digest, "rows": len(labels), "rows_kept": len(self.x), "features": self.x.shape[1],
            "classes": self.classes, "classes_dropped": dropped, "train": len(self.x_train),
            "test": len(self.x_test)}


# ---- the trees as an instance has them, and points to compare them with those of the library

def below(threshold):
    """The largest 32-bit number that does not exceed a threshold of scikit-learn."""
    value = numpy.float32(threshold)  # the nearest one
    if float(value) > threshold:
        value = numpy.nextafter(value, numpy.float32(-numpy.inf))
    if not float(value) <= threshold < float(numpy.nextafter(value, numpy.float32(numpy.inf))):
        sys.exit(f"the threshold {threshold} has no largest 32-bit number below it")
    return float(value)


def export(forest, features):
    """The thresholds of a forest, feature by feature, and its trees as lists of nodes, for the hard vote and
    for the soft vote. Also the number of the thresholds of scikit-learn, before those that no 32-bit number
    separates are one, and the power of two by which the fractions of the leaves are multiplied."""
    used, written = ([set() for _ in range(features)] for _ in range(2))
    for estimator in forest.estimators_:
        tree = estimator.tree_
        for node in numpy.flatnonzero(tree.children_left != tree.children_right):
            used[tree.feature[node]].add(float(tree.threshold[node]))
            written[tree.feature[node]].add(below(tree.threshold[node]))
    thresholds = [sorted(values) for values in written]
    # the fractions of every node, each as an integer over a power of two
    ratios = [[[float(v).as_integer_ratio() for v in value[0]] for value in estimator.tree_.value]
              for estimator in forest.estimators_]
    scale = max(den.bit_length() - 1 for tree in ratios for node in tree for _, den in node)
    trees = {"hard": [], "soft": []}
    for estimator, ratios_of in zip(forest.estimators_, ratios):
        tree = estimator.tree_
        nodes = {"hard": [], "soft": []}
        for node in range(tree.node_count):
            if tree.children_left[node] == tree.children_right[node]:  # a leaf
                most = int(numpy.argmax(tree.value[node][0]))  # the first of the most frequent
                nodes["hard"].append({"v": [int(c == most) for c in range(forest.n_classes_)]})
                nodes["soft"].append({"v": [num << (scale - (den.bit_length() - 1)) for num, den in ratios_of[node]]})
            else:
                f = int(tree.feature[node])
                test = {"f": f, "q": thresholds[f].index(below(tree.threshold[node])) + 1,
                        "l": int(tree.children_left[node]), "r": int(tree.children_right[node])}
                nodes["hard"].append(test)
                nodes["soft"].append(test)
        trees["hard"].append(nodes["hard"])
        trees["soft"].append(nodes["soft"])
    return thresholds, trees, sum(map(len, used)), scale


def probes(thresholds, rows, generator):
    """Points to compare the trees written with those of the library, as 32-bit numbers. For each threshold,
    the 32-bit values at it, just below it and just above it, on five rows of the dataset; then four thousand
    points whose every feature is a value of the dataset or, three times in four, one of these values at a
    threshold of the feature."""
    seen = numpy.asarray(rows, dtype=numpy.float32)
    beside = []
    for values in thresholds:
        at = numpy.array(values, dtype=numpy.float32)
        beside.append(numpy.concatenate([numpy.nextafter(at, numpy.float32(-numpy.inf)), at,
                                         numpy.nextafter(at, numpy.float32(numpy.inf))]))
    points = []
    for f, values in enumerate(beside):
        for value in values:
            chosen = seen[generator.randint(0, len(seen), size=5)].copy()
            chosen[:, f] = value
            points.append(chosen)
    drawn = seen[generator.randint(0, len(seen), size=4000)].copy()
    for f, values in enumerate(beside):
        if len(values):
            moved = generator.randint(0, 4, size=len(drawn)) > 0
            drawn[moved, f] = values[generator.randint(0, len(values), size=int(moved.sum()))]
    return numpy.concatenate(points + [drawn])


def cells_of(thresholds, rows):
    """For each row, read as 32-bit numbers: on each feature, the number of the thresholds below."""
    seen = numpy.asarray(rows, dtype=numpy.float32).astype(numpy.float64)
    columns = [numpy.searchsorted(numpy.array(t, dtype=numpy.float64), seen[:, f], side="left")
               for f, t in enumerate(thresholds)]
    return numpy.stack(columns, axis=1)


def walk(nodes, cells):
    """For each cell vector, the leaf that it reaches in a tree of an instance."""
    feature, q = (numpy.array([node.get(key, 0) for node in nodes]) for key in ("f", "q"))
    # a leaf stays where it is
    left, right = (numpy.array([node.get(key, place) for place, node in enumerate(nodes)]) for key in ("l", "r"))
    at = numpy.zeros(len(cells), dtype=int)
    for _ in nodes:  # left if the cell is below the threshold number q
        to_the_left = cells[numpy.arange(len(cells)), feature[at]] < q[at]
        at = numpy.where(to_the_left, left[at], right[at])
    return at


def sums_of(trees, cells, classes):
    """For each cell vector, the exact sums of the integers of the leaves that it reaches, one for each class:
    Python integers, of any size."""
    sums = numpy.zeros((len(cells), classes), dtype=object)
    for nodes in trees:
        held = numpy.array([node.get("v", [0] * classes) for node in nodes], dtype=object).reshape(-1, classes)
        sums += held[walk(nodes, cells)]
    return sums


def first_greatest(sums):
    """The class of each row of sums: the first class with the greatest sum."""
    return numpy.array([max(range(len(row)), key=lambda c: (row[c], -c)) for row in sums], dtype=int)


# ---- what is written, or compared with ensembles/

def content(name, thresholds, trees, data, cells_test):
    """The lines of the file of an ensemble: the model, then its twenty samples."""
    line = ensembles.descriptions()[name]
    of_depth = "" if line["depth"] == 3 else f"{line['depth']}-"
    seen = numpy.asarray(data.x_test, dtype=numpy.float32)
    lines = [{"vote": line["kind"], "thresholds": [[exact(t) for t in values] for values in thresholds],
              "trees": trees}]
    lines += [{"id": f"{data.name}-{of_depth}{line['size']}-{k + 1:02d}", "cells": cells_test[i].tolist(),
               "sample": [exact(v) for v in seen[i]], "row": int(data.row_test[i])}
              for k, i in enumerate(data.drawn)]
    return "".join(json.dumps(line, separators=(",", ":")) + "\n" for line in lines).encode()


def finish(name, lines, said, out):
    """Write an ensemble in the folder `out`, or compare it with that of ensembles/."""
    known = ensembles.descriptions()[name]
    said = {**{key: known[key] for key in ("ensemble", "dataset", "kind", "depth", "size")}, **said}
    if out:
        with open(os.path.join(out, name + ".jsonl.gz"), "wb") as f, gzip.GzipFile("", "wb", 9, f, 0) as g:
            g.write(lines)
        with open(os.path.join(out, "descriptions.jsonl"), "a") as f:
            f.write(json.dumps({key: said[key] for key in known}, separators=(",", ":")) + "\n")
        return
    with gzip.open(os.path.join(ensembles.FOLDER, name + ".jsonl.gz")) as f:
        if f.read() != lines:
            sys.exit(f"{name}: not the ensemble of ensembles/")
    if said != known:
        sys.exit(f"{name}: not its line of ensembles/descriptions.jsonl: " + ", ".join(
            key for key in known if said.get(key) != known[key]))


def of_the_samples(thresholds, trees, data, cells_test, classes, predicted):
    """What the description of an ensemble says of its size and of its samples."""
    drawn = data.drawn
    return {"M": sum(map(len, thresholds)), "nodes": sum(map(len, trees)),
            "leaves": sum("v" in node for nodes in trees for node in nodes),
            "sample_rows": data.row_test[drawn].tolist(),
            "distinct_inputs": len({tuple(cells_test[i]) for i in drawn}),
            "sample_classes": classes[drawn].tolist(), "sample_classes_predict": predicted[drawn].tolist(),
            "sample_labels": data.y_test[drawn].tolist()}


# ---- a forest

def as_the_library(forest, points):
    """The class that scikit-learn gives each point, computed again as it computes it: the fractions of the
    leaves reached are added in floating point, in the order of the trees, the sums are divided by the number of
    the trees, and the first class with the greatest result is taken."""
    sums = numpy.zeros((len(points), forest.n_classes_), dtype=numpy.float64)
    for estimator in forest.estimators_:
        of_leaves = estimator.predict_proba(points)
        # what a tree gives a point is what its leaf stores: the numbers written in the instance
        if not (of_leaves == estimator.tree_.value[estimator.apply(points)][:, 0, :]).all():
            sys.exit("a tree of scikit-learn does not give a point the fractions stored in its leaf")
        sums += of_leaves
    return (sums / len(forest.estimators_)).argmax(axis=1)


def compared(forest, thresholds, trees, scale, points, label):
    """Compare a forest with the library on some points: the leaves reached and the two votes. Returns the
    classes of the points under each vote, how many have another class for `predict` than for the exact sums,
    and the largest difference of the exact sums of two such classes."""
    cells, size = cells_of(thresholds, points), len(forest.estimators_)
    votes = numpy.zeros((len(points), forest.n_classes_), dtype=int)
    for estimator, nodes in zip(forest.estimators_, trees["hard"]):
        if (walk(nodes, cells) != estimator.apply(points)).any():
            sys.exit(f"{label}: a point does not reach the leaf of scikit-learn")
        votes[numpy.arange(len(points)), estimator.predict(points).astype(int)] += 1
    hard = first_greatest(sums_of(trees["hard"], cells, forest.n_classes_))
    if (hard != votes.argmax(axis=1)).any():
        sys.exit(f"{label}: not the hard vote of the trees of scikit-learn")
    predicted = as_the_library(forest, points)
    if (predicted != forest.predict(points)).any():
        sys.exit(f"{label}: not the soft vote of scikit-learn, computed again")
    # Where `predict` gives another class than the exact sums, the exact sums of the two classes differ by
    # less than what the library can lose: with n trees, n - 1 additions for each of the two classes, each
    # rounded by at most 2^-53 of a sum that is at most n, and two divisions, less than n^2 / 2^51 in all.
    sums = sums_of(trees["soft"], cells, forest.n_classes_)
    soft, largest = first_greatest(sums), fractions.Fraction(0)
    other = numpy.flatnonzero(soft != predicted)
    for i in other:
        gap = fractions.Fraction(int(sums[i][soft[i]] - sums[i][predicted[i]]), 2 ** scale)
        if not 0 <= gap < fractions.Fraction(size ** 2, 2 ** 51):
            sys.exit(f"{label}: predict gives another class, and not by its rounding")
        largest = max(largest, gap)
    return {"hard": hard, "soft": soft}, len(other), largest


def same_trees(smaller, forest):
    """Whether a forest begins with the trees of a smaller one."""
    return all((getattr(a.tree_, part) == getattr(b.tree_, part)).all()
               for a, b in zip(smaller.estimators_, forest.estimators_)
               for part in ("feature", "threshold", "children_left", "children_right", "value"))


def train(data, depth, names, out):
    """The three forests of a dataset and a depth, under the two votes: those of `names`."""
    smaller = None
    for size in SIZES:
        label = f"{data.name}, depth {depth}, {size} trees"
        forest = RandomForestClassifier(n_estimators=size, max_depth=depth, random_state=SEED)
        forest.fit(data.x_train, data.y_train)
        thresholds, trees, of_scikit_learn, scale = export(forest, data.x.shape[1])
        near = probes(thresholds, data.x, numpy.random.RandomState(SEED))
        compared(forest, thresholds, trees, scale, data.x, label)
        classes, other_test, gap_test = compared(forest, thresholds, trees, scale, data.x_test, label)
        _, other_near, gap_near = compared(forest, thresholds, trees, scale, near, label)
        _, other_samples, _ = compared(forest, thresholds, trees, scale, data.x_test[data.drawn], label)
        predicted, cells_test = forest.predict(data.x_test).astype(int), cells_of(thresholds, data.x_test)
        nested = smaller is not None and same_trees(smaller, forest)
        beginning, smaller = (len(smaller.estimators_) if nested else None), forest
        for kind in ("hard", "soft"):
            name = ensembles.name(data.name, kind, depth, size)
            if name not in names:
                continue
            said = {**data.said, "thresholds_of_scikit_learn": of_scikit_learn, "probe_points": len(near),
                    "first_trees_are_the_forest_of": beginning,
                    "test_correct_hard_vote": int((classes["hard"] == data.y_test).sum()),
                    "test_correct_soft_vote": int((predicted == data.y_test).sum()),
                    **of_the_samples(thresholds, trees[kind], data, cells_test, classes[kind], predicted)}
            if kind == "soft":
                said.update({
                    "scale_bits": scale,
                    "other_class_than_predict": {"samples": other_samples, "test": other_test, "probes": other_near},
                    "largest_gap_of_two_such_classes": str(max(gap_test, gap_near)),
                    "test_correct_exact_soft_vote": int((classes["soft"] == data.y_test).sum())})
            finish(name, content(name, thresholds, trees[kind], data, cells_test), said, out)
        print(f"{label}: M = {sum(map(len, thresholds))}, " + ("written" if out else "the same"), flush=True)


def asked(kinds, text):
    """The options of the two scripts that train: the folder of the datasets, the names of the ensembles of some
    kinds, and where to write."""
    parser = argparse.ArgumentParser(description=text)
    parser.add_argument("folder", help="the folder of the CSV files, one at <name>/<name>.csv")
    parser.add_argument("only", nargs="*", metavar="NAME", help="some ensembles, or all those of some datasets")
    parser.add_argument("--write", metavar="OUT", help="write the ensembles in this folder: it must not exist")
    args = parser.parse_args()
    if args.write:
        os.makedirs(args.write)
    names = [name for name in ensembles.chosen(args.only) if ensembles.descriptions()[name]["kind"] in kinds]
    return args.folder, names, args.write


def main():
    folder, names, out = asked(("hard", "soft"), "Train the random forests of the paper again.")
    lines = [ensembles.descriptions()[name] for name in names]
    for dataset in dict.fromkeys(line["dataset"] for line in lines):
        data = Dataset(folder, dataset)
        for depth in DEPTHS:
            if any((line["dataset"], line["depth"]) == (dataset, depth) for line in lines):
                train(data, depth, names, out)
    print(f"{len(names)} ensembles " + (f"written in {out}" if out else "the same as those of ensembles/")
          + f", with scikit-learn {sklearn.__version__} and numpy {numpy.__version__}")


if __name__ == "__main__":
    main()
