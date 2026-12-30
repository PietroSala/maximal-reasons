#!/usr/bin/env python3
"""Train the boosted trees of the paper again, and compare them with those of ensembles/.

    python3 -I scripts/train_boosted.py FOLDER                 all of them
    python3 -I scripts/train_boosted.py FOLDER iris letter      those of some datasets
    python3 -I scripts/train_boosted.py FOLDER --write OUT      write them in OUT in the place of comparing

The runs do not need this script. FOLDER is that of scripts/train_forests.py, whose functions this script
uses: what is said there of the classes, of the split, of the twenty samples and of the probe points holds
here. For each dataset the script trains with XGBoost one ensemble of each depth, 3, 4 or 5, and of each
size, 20, 50 or 100 rounds; the other parameters are as they are given, on one thread, with the seed
20261231, which these parameters do not use.

XGBoost gives a point some scores. With two classes there is one, that of the second class, and a round adds
one tree; the point has the second class if its score is above 0. With more classes there is one for each
class, and a round adds one tree for each; the point has the first class with the greatest score. A score is a
number at the start plus the numbers of the leaves reached in the trees of the class. So with two classes the
first class has the score 0, and in both cases the class is the first one with the greatest score.

The library computes with 32-bit numbers. An ensemble of this repository is the one that it computes, and no
number is rounded:

* a test of the library is x < t, on 32-bit numbers, and goes left if it holds; a test of an instance goes
  left at the threshold too. So the threshold is written as the largest 32-bit number below t. For a 32-bit
  input the test is the same;
* the number of a leaf is an integer over a power of two. It is written as an integer: the number times a
  power of two that makes integers of all the leaves and of the numbers at the start, the least one for the
  ensemble (`scale_bits` in the descriptions). A leaf holds it for the class of its tree, and 0 for the
  others;
* the numbers at the start are one more tree, the last one, which is a leaf. They are those that the library
  uses: with two classes its file keeps a probability in their place, so the script takes the trees out of the
  model and asks the library the scores of a point.

Before it goes on, the script compares each ensemble with the library, on every row of the dataset and on the
probe points. It requires that

1. in every tree a point reaches the leaf of the library; and the rows reach every leaf;
2. the integer of this leaf, over the power of two, is the score that the library gives the point for this
   round alone, with 0 at the start;
3. the numbers at the start and those of the leaves reached, added in 32 bits in the order of the trees, are
   the scores of the library, to the last bit;
4. the class of the exact sums is the one that `predict` gives, or their exact sums differ by less than what
   the library can lose, a bound known before looking. With n rounds, let B be the greatest, over the
   classes, of the sum of the largest absolute values of the leaves of its trees and of its number at the
   start. Each of the n additions is rounded by at most 2^-24 of a sum that is at most B, or little more: a
   score is less than n B / 2^23 away from the exact one. `predict` then makes probabilities of the scores, in
   32 bits too, and takes the second class if its probability is above 1/2, or the first class with the
   greatest one: a class whose score is 2^-21 or more below the greatest, or 0 or less with two classes, is
   never taken. So the exact sums of the two classes differ by less than n B / 2^22 + 2^-21.

The points where `predict` gives another class than the exact sums are counted in the descriptions
(`other_class_than_predict`), with the largest difference of the exact sums of the two classes.
"""
import fractions
import json
import os
import sys

import numpy
import sklearn
import xgboost

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I leaves this folder out
import ensembles  # noqa: E402
from ensembles import SIZES  # noqa: E402
from train_forests import (DEPTHS, SEED, Dataset, asked, cells_of, content, finish, first_greatest,  # noqa: E402
                           of_the_samples, probes, walk)


def trained(rounds, depth, x_train, y_train):
    """An ensemble of XGBoost, and its model: what the library writes in its own file."""
    ensemble = xgboost.XGBClassifier(n_estimators=rounds, max_depth=depth, random_state=SEED, n_jobs=1)
    ensemble.fit(x_train, y_train)
    return ensemble, json.loads(ensemble.get_booster().save_raw("json").decode())


def at_the_start(model, classes):
    """The numbers at the start, one for each class, as 32-bit numbers: the scores that the library gives a
    point when the trees are taken out of the model."""
    learner = model["learner"]
    inside = learner["gradient_booster"]["model"]
    empty = {**inside, "trees": [], "tree_info": [], "iteration_indptr": [0],
             "gbtree_model_param": {**inside["gbtree_model_param"], "num_trees": "0"}}
    empty = {**model, "learner": {**learner, "gradient_booster": {**learner["gradient_booster"], "model": empty}}}
    booster = xgboost.Booster()
    booster.load_model(bytearray(json.dumps(empty).encode()))
    point = numpy.zeros((1, int(learner["learner_model_param"]["num_feature"])), dtype=numpy.float32)
    scores = booster.predict(xgboost.DMatrix(point), output_margin=True).ravel()
    return numpy.concatenate([numpy.zeros(1, dtype=numpy.float32), scores]) if classes == 2 else scores


def export(model, classes):
    """The thresholds of an ensemble, feature by feature; its trees as lists of nodes, in the order of the
    library, and the numbers at the start as the last one; the class of each tree of the library; and the
    power of two by which the numbers are multiplied."""
    inside = model["learner"]["gradient_booster"]["model"]
    start = at_the_start(model, classes)
    written = [set() for _ in range(int(model["learner"]["learner_model_param"]["num_feature"]))]
    parts, scale = [], max(float(v).as_integer_ratio()[1].bit_length() - 1 for v in start)
    for tree in inside["trees"]:
        # a tree of tests on numbers, with one number in a leaf and no node deleted
        param = tree["tree_param"]
        if any(tree["split_type"]) or param["num_deleted"] != "0" or param["size_leaf_vector"] != "1":
            sys.exit("a tree of XGBoost of another kind")
        # at a leaf the number of the leaf, at an inner node the number of its test
        numbers = numpy.array(tree["split_conditions"], dtype=numpy.float32)
        leaf = numpy.array(tree["left_children"]) == -1
        below = numpy.nextafter(numbers, numpy.float32(-numpy.inf))
        for node in numpy.flatnonzero(~leaf):
            written[tree["split_indices"][node]].add(float(below[node]))
        scale = max([scale] + [float(v).as_integer_ratio()[1].bit_length() - 1 for v in numbers[leaf]])
        parts.append((tree, numbers, leaf, below))
    whole = lambda v: int(fractions.Fraction(float(v)) * 2 ** scale)
    thresholds = [sorted(values) for values in written]
    of = [1] * len(parts) if classes == 2 else inside["tree_info"]
    trees = []
    for (tree, numbers, leaf, below), c in zip(parts, of):
        nodes = []
        for node in range(len(leaf)):
            if leaf[node]:
                nodes.append({"v": [whole(numbers[node]) if k == c else 0 for k in range(classes)]})
            else:
                f = tree["split_indices"][node]
                nodes.append({"f": f, "q": thresholds[f].index(float(below[node])) + 1,
                              "l": tree["left_children"][node], "r": tree["right_children"][node]})
        trees.append(nodes)
    return thresholds, trees + [[{"v": [whole(v) for v in start]}]], of, scale


def scores_of(ensemble, points, classes, **more):
    """The scores that the library gives some points: one column for each class that has one."""
    return ensemble.predict(points, output_margin=True, **more).reshape(len(points), 1 if classes == 2 else classes)


def compared(ensemble, thresholds, trees, of, scale, points, every_leaf, label):
    """Compare an ensemble with the library on some points: 1, 2 and 3 of the list above. Returns the exact
    sums of the points, one for each class, as integers."""
    classes = len(trees[-1][0]["v"])
    cells = cells_of(thresholds, points)
    leaves = ensemble.apply(points).reshape(len(points), len(of))
    first = 1 if classes == 2 else 0  # the class of the first column of the scores
    start = numpy.array([float(fractions.Fraction(v, 2 ** scale)) for v in trees[-1][0]["v"]], dtype=numpy.float32)
    added = numpy.tile(start[first:], (len(points), 1))
    sums = numpy.tile(numpy.array(trees[-1][0]["v"], dtype=object), (len(points), 1))
    nothing = numpy.zeros((len(points), 1 if classes == 2 else classes), dtype=numpy.float32)
    a_round = len(of) // ensemble.n_estimators
    for k, (nodes, c) in enumerate(zip(trees, of)):
        if k % a_round == 0:
            alone = scores_of(ensemble, points, classes, base_margin=nothing,
                              iteration_range=(k // a_round, k // a_round + 1))
        at = walk(nodes, cells)
        if (at != leaves[:, k]).any():
            sys.exit(f"{label}: a point does not reach the leaf of XGBoost")
        if every_leaf and len(numpy.unique(at)) != sum("v" in node for node in nodes):
            sys.exit(f"{label}: a leaf that no row reaches")
        held = numpy.array([node["v"][c] if "v" in node else 0 for node in nodes], dtype=object)
        values = numpy.array([float(fractions.Fraction(v, 2 ** scale)) for v in held])
        if (values[at] != alone[:, c - first]).any():
            sys.exit(f"{label}: a leaf without the number of XGBoost")
        added[:, c - first] += values[at].astype(numpy.float32)
        sums[:, c] += held[at]
    if added.dtype != numpy.float32 or (added != scores_of(ensemble, points, classes)).any():
        sys.exit(f"{label}: not the scores of XGBoost, added again in 32 bits")
    return sums


def classes_of(ensemble, sums, points, bound, label):
    """The classes of some points, by their exact sums and by `predict`, how many are not the same, and the
    largest difference of the exact sums of two such classes, which must be below the bound: 4 above."""
    predicted, classes, largest = ensemble.predict(points).astype(int), first_greatest(sums), 0
    other = numpy.flatnonzero(classes != predicted)
    for i in other:
        gap = sums[i][classes[i]] - sums[i][predicted[i]]
        if not 0 <= gap < bound:
            sys.exit(f"{label}: predict gives another class, and not by its rounding")
        largest = max(largest, gap)
    return classes, predicted, len(other), largest


def train(data, depth, names, out):
    """The three ensembles of a dataset and a depth: those of `names`."""
    smaller, classes = [], len(data.classes)
    for rounds in SIZES:
        name, label = ensembles.name(data.name, "boosted", depth, rounds), f"{data.name}, depth {depth}, {rounds} rounds"
        ensemble, model = trained(rounds, depth, data.x_train, data.y_train)
        thresholds, trees, of, scale = export(model, classes)
        # the bound of the point 4 above, times the power of two: with the integers of the leaves
        most = [sum(max(abs(node["v"][c]) for node in nodes if "v" in node) for nodes in trees)
                for c in range(classes)]
        bound = fractions.Fraction(rounds * max(most), 2 ** 22) + fractions.Fraction(2 ** scale, 2 ** 21)
        near = probes(thresholds, data.x, numpy.random.RandomState(SEED))
        other, largest, of_points = {}, 0, {}
        for some, points in (("samples", data.x_test[data.drawn]), ("test", data.x_test), ("rows", data.x),
                             ("probes", near)):
            sums = compared(ensemble, thresholds, trees, of, scale, points, some == "rows", label)
            *of_points[some], other[some], gap = classes_of(ensemble, sums, points, bound, label)
            largest = max(largest, gap)
        in_test, predicted = of_points["test"]
        cells_test = cells_of(thresholds, data.x_test)
        # the smaller ensemble of the dataset and the depth is the beginning of this one, tree by tree
        inside = model["learner"]["gradient_booster"]["model"]["trees"]
        nested = bool(smaller) and smaller == inside[:len(smaller)]
        beginning, smaller = (SIZES[SIZES.index(rounds) - 1] if nested else None), inside
        if name in names:
            said = {**data.said, "probe_points": len(near), "trees_of_the_instance": len(trees),
                    "first_trees_are_the_forest_of": beginning,
                    "test_correct_exact_sums": int((in_test == data.y_test).sum()),
                    "test_correct_predict": int((predicted == data.y_test).sum()),
                    **of_the_samples(thresholds, trees, data, cells_test, in_test, predicted),
                    "scale_bits": scale, "other_class_than_predict": other,
                    "largest_gap_of_two_such_classes": str(fractions.Fraction(int(largest), 2 ** scale))}
            finish(name, content(name, thresholds, trees, data, cells_test), said, out)
        print(f"{label}: M = {sum(map(len, thresholds))}, " + ("written" if out else "the same"), flush=True)


def main():
    folder, names, out = asked(("boosted",), "Train the boosted trees of the paper again.")
    lines = [ensembles.descriptions()[name] for name in names]
    for dataset in dict.fromkeys(line["dataset"] for line in lines):
        data = Dataset(folder, dataset)
        for depth in DEPTHS:
            if any((line["dataset"], line["depth"]) == (dataset, depth) for line in lines):
                train(data, depth, names, out)
    print(f"{len(names)} ensembles " + (f"written in {out}" if out else "the same as those of ensembles/")
          + f", with XGBoost {xgboost.__version__}, scikit-learn {sklearn.__version__} and numpy {numpy.__version__}")


if __name__ == "__main__":
    main()
