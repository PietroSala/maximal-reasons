#!/usr/bin/env python3
"""The tests of scripts/train_forests.py and scripts/train_boosted.py.

    python3 tests/training.py

They need scikit-learn, XGBoost and NumPy, as the scripts do, and no dataset.

1. On small datasets drawn at random, with two, three and five classes, the scripts train, export and compare
   with the library, as they do for the paper. The features have what a threshold can get wrong: a few values
   on a grid, so that many rows are at a threshold; zeros; numbers of 64 bits that 32 bits do not hold; and the
   smallest 32-bit numbers, on both sides of 0.
2. The instance is then read by another code, from its text, as docs/SPEC.md says: the thresholds as exact
   decimal numbers, the trees walked one node after the other, the integers added. It must give the sums of the
   script. In a forest every leaf must hold the fractions of the library, exactly; in boosted trees the sums
   differ from the scores of the library by less than the bound.
3. Faults planted in a copy of each script, one at a time, in what the export can get wrong. The comparison
   with the library, or the reading of 2, must stop on each of them.
"""
import fractions
import json
import os
import sys
import types

import numpy
from sklearn.ensemble import RandomForestClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import train_boosted  # noqa: E402
import train_forests  # noqa: E402

SIZES = [(2, 1), (2, 12), (2, 40), (3, 9), (5, 9), (5, 25)]  # the classes, and the trees or rounds


def drawn(generator, classes):
    """The rows and the classes of a small dataset."""
    n = 240
    least = numpy.nextafter(numpy.float32(0), numpy.float32(1))
    x = numpy.stack([
        generator.randint(-4, 5, n) / 2,
        generator.randint(0, 10, n),
        generator.normal(size=n),
        generator.randint(-3, 4, n) * float(least),
    ], axis=1)
    score = x[:, 0] + x[:, 1] / 3 + numpy.sign(x[:, 3]) + x[:, 2] + generator.normal(size=n)
    # classes of different sizes: with as many rows in each the numbers at the start of XGBoost are all 0
    shares = numpy.cumsum(numpy.arange(1, classes + 1))
    return x, numpy.searchsorted(numpy.quantile(score, shares[:-1] / shares[-1]), score)


def slowly(thresholds, trees, points):
    """The sums of some points, by the words of the specification, from the text of an instance."""
    text = json.dumps({"thresholds": [[train_forests.exact(t) for t in values] for values in thresholds],
                       "trees": trees})
    instance = json.loads(text)
    thresholds = [[fractions.Fraction(t) for t in values] for values in instance["thresholds"]]
    sums = []
    for point in points:
        values = [fractions.Fraction(float(v)) for v in point]
        cells = [sum(1 for t in of_feature if t < v) for of_feature, v in zip(thresholds, values)]
        total = None
        for nodes in instance["trees"]:
            node = nodes[0]
            while "v" not in node:
                node = nodes[node["l"] if cells[node["f"]] < node["q"] else node["r"]]
            total = node["v"] if total is None else [a + b for a, b in zip(total, node["v"])]
        sums.append(total)
    return sums


def forests(script, quiet=False):
    """The forests of scikit-learn, with the two votes."""
    compared = other = 0
    for seed, (classes, size) in enumerate(SIZES):
        generator = numpy.random.RandomState(seed)
        x, y = drawn(generator, classes)
        forest = RandomForestClassifier(n_estimators=size, max_depth=3 + seed % 3, random_state=seed).fit(x, y)
        thresholds, trees, _, scale = script.export(forest, x.shape[1])
        near = script.probes(thresholds, x, generator)[-6000:]
        label = f"{classes} classes, {size} trees"
        for points in (x, near):
            other += script.compared(forest, thresholds, trees, scale, points, label)[1]
            compared += len(points)
        few = numpy.asarray(near[-150:], dtype=numpy.float32)
        for vote in ("hard", "soft"):
            sums = script.sums_of(trees[vote], script.cells_of(thresholds, few), classes)
            assert slowly(thresholds, trees[vote], few) == [list(row) for row in sums], label
        for estimator, hard, soft in zip(forest.estimators_, trees["hard"], trees["soft"], strict=True):
            for fraction, one, integers in zip(estimator.tree_.value[:, 0], hard, soft, strict=True):
                if "v" in one:
                    held = [fractions.Fraction(v, 2 ** scale) for v in integers["v"]]
                    assert held == [fractions.Fraction(float(v)) for v in fraction], label
                    assert one["v"].index(1) == held.index(max(held)) and sum(one["v"]) == 1, label
    if not quiet:
        print(f"Forests: {compared:,} points reach the leaves of scikit-learn; {other} with another class than predict")


def boosted_trees(script, quiet=False):
    """The boosted trees of XGBoost."""
    compared = other = 0
    for seed, (classes, rounds) in enumerate(SIZES):
        generator = numpy.random.RandomState(seed)
        x, y = drawn(generator, classes)
        ensemble, model = script.trained(rounds, 3 + seed % 3, x, y)
        thresholds, trees, of, scale = script.export(model, classes)
        near = script.probes(thresholds, x, generator)[-6000:]
        label = f"{classes} classes, {rounds} rounds"
        for points, every_leaf in ((x, True), (near, False)):
            sums = script.compared(ensemble, thresholds, trees, of, scale, points, every_leaf, label)
            other += int((script.first_greatest(sums) != ensemble.predict(points)).sum())
            compared += len(points)
        few = numpy.asarray(near[-150:], dtype=numpy.float32)
        found = slowly(thresholds, trees, few)
        sums = script.compared(ensemble, thresholds, trees, of, scale, few, False, label)
        assert found == [list(row) for row in sums], label
        most = max(sum(max(abs(node["v"][c]) for node in nodes if "v" in node) for nodes in trees)
                   for c in range(classes))
        bound = fractions.Fraction(rounds * most, 2 ** (scale + 23))
        for row, scores in zip(found, script.scores_of(ensemble, few, classes)):
            for exact, score in zip(row[-len(scores):], scores):
                assert abs(fractions.Fraction(exact, 2 ** scale) - fractions.Fraction(float(score))) < bound, label
    if not quiet:
        print(f"Boosted trees: {compared:,} points have the leaves and the scores of XGBoost; {other} with another "
              "class than predict")


# what is wrong, the text of the script, the text in its place
OF_THE_FORESTS = [
    ("a threshold is the 32-bit number nearest to that of the library",
     "    if float(value) > threshold:\n", "    if False:\n"),
    ("a leaf votes for the last of its most frequent classes",
     "most = int(numpy.argmax(tree.value[node][0]))",
     "most = forest.n_classes_ - 1 - int(numpy.argmax(tree.value[node][0][::-1]))"),
    ("a fraction is cut to fewer bits",
     "num << (scale - (den.bit_length() - 1))", "(num << (scale - (den.bit_length() - 1))) & -2"),
    ("a fraction loses its power of two", "num << (scale - (den.bit_length() - 1))", "num"),
    ("the two children are exchanged",
     '"l": int(tree.children_left[node]), "r": int(tree.children_right[node])',
     '"r": int(tree.children_left[node]), "l": int(tree.children_right[node])'),
    ("a threshold has the number of the one before it",
     ".index(below(tree.threshold[node])) + 1", ".index(below(tree.threshold[node]))"),
    ("a point goes right at the threshold", 'side="left")', 'side="right")'),
]
OF_THE_BOOSTED_TREES = [
    ("a threshold is the number of the test, not the one below it",
     "below = numpy.nextafter(numbers, numpy.float32(-numpy.inf))", "below = numbers"),
    ("the start is the probability of the file, not the score",
     "scores = booster.predict(xgboost.DMatrix(point), output_margin=True).ravel()",
     "scores = booster.predict(xgboost.DMatrix(point)).ravel()"),
    ("the numbers at the start are left out",
     'trees + [[{"v": [whole(v) for v in start]}]]', 'trees + [[{"v": [0 for v in start]}]]'),
    ("a leaf counts for the next class",
     "whole(numbers[node]) if k == c else 0", "whole(numbers[node]) if k == (c + 1) % classes else 0"),
    ("the integers have one bit too few", "return thresholds, trees + ",
     "scale += 1\n    return thresholds, trees + "),
    ("a leaf is cut to fewer bits", "whole = lambda v: int(fractions.Fraction(float(v)) * 2 ** scale)",
     "whole = lambda v: int(fractions.Fraction(float(v)) * 2 ** scale) & -2"),
    ("the two children are exchanged",
     '"l": tree["left_children"][node], "r": tree["right_children"][node]',
     '"r": tree["left_children"][node], "l": tree["right_children"][node]'),
    ("a threshold has the number of the one before it",
     ".index(float(below[node])) + 1", ".index(float(below[node]))"),
]


def planted(name, test, faults):
    """Each fault is one replacement in the text of a script; the test must stop on the copy."""
    path = os.path.join(ROOT, "scripts", name + ".py")
    with open(path) as f:
        source = f.read()
    for fault, old, new in faults:
        assert source.count(old) == 1, fault
        copy = types.ModuleType("planted")
        copy.__file__ = path
        exec(compile(source.replace(old, new), path, "exec"), copy.__dict__)
        try:
            test(copy, quiet=True)
        except (SystemExit, AssertionError) as stopped:
            print(f"  caught: {fault} ({stopped or 'the reading of the instance'})")
        else:
            raise AssertionError("a planted fault is not caught: " + fault)
    print(f"Faults planted in {name}.py: {len(faults)}, each one caught")


if __name__ == "__main__":
    forests(train_forests)
    boosted_trees(train_boosted)
    planted("train_forests", forests, OF_THE_FORESTS)
    planted("train_boosted", boosted_trees, OF_THE_BOOSTED_TREES)
    print("all the tests passed")
