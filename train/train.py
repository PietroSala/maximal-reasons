"""Trains an ensemble on a dataset of the reader, and writes it as instances of the program.

The page of this folder runs this file in the browser (worker.js), with the scikit-learn and the XGBoost of
Pyodide. It is plain Python: with the same libraries it runs outside the browser too, as the tests do.

`train` divides the rows, trains the ensemble and makes of it what an instance holds (docs/SPEC.md, section 1):

- a threshold is the one of the library for 32-bit inputs, which both libraries read. scikit-learn goes left if
  the value is at most a 64-bit threshold: the instance has the largest 32-bit number that does not exceed it.
  XGBoost goes left if the value is below a 32-bit threshold: the instance has the largest 32-bit number below it;
- under the hard vote a leaf has 1 for its most frequent class, the first one in a tie, and 0 for the others;
- under the soft vote a leaf has the shares of its classes in units of 10^-12, which add up to 10^12;
- in boosted trees a leaf has the number of the library for the class of its tree, in units of 10^-9. With two
  classes the library has one score, that of the second class. If the scores do not start from zero, the numbers
  at the start are one more tree, the last one, which is a leaf.

The class of a point is the first one with the greatest sum. The units keep the integers short; they round the
numbers of the library far below what the library itself loses when it adds them. So near a tie the class may be
another one, and `train` counts where it is: on every row, and on points whose features are at a threshold, just
below it or just above it.
"""
import json
from decimal import Decimal

import numpy
import sklearn
import xgboost
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

SHARES = 10 ** 12
PARTS = 10 ** 9
POINTS = 2000
FLOAT = numpy.float32

made = None  # the last ensemble trained, for `samples`


def exact(x):
    """A binary floating-point number with all its decimals."""
    return "0" if float(x) == 0 else format(Decimal(float(x)), "f")


# ---- the rows

def divided(y, classes, test):
    """The rows for training and those of the test part, in the order in which they are used."""
    if "rows" in test:
        chosen = numpy.array(test["rows"], dtype=int)
        train = numpy.setdiff1d(numpy.arange(len(y)), chosen)
    else:
        train, chosen = train_test_split(numpy.arange(len(y)), test_size=test["percent"] / 100,
                                         random_state=test["seed"], stratify=y if test["stratified"] else None)
    empty = [name for c, name in enumerate(classes) if not (y[train] == c).any()]
    if empty:
        raise ValueError(f"no row of the class {empty[0]} is left for training")
    return train, chosen


# ---- the trees, as an instance has them

def at_most(thresholds):
    """The largest 32-bit numbers that do not exceed some 64-bit ones."""
    near = thresholds.astype(FLOAT)
    return numpy.where(near.astype(float) > thresholds, numpy.nextafter(near, FLOAT(-numpy.inf)), near)


def shares(counts):
    """The shares of some counts, as integers that add up to SHARES: rounded down, and the units that are
    missing go to the largest remainders."""
    total = sum(counts)
    parts = [divmod(count * SHARES, total) for count in counts]
    order = sorted(range(len(parts)), key=lambda c: -parts[c][1])
    more = set(order[:SHARES - sum(whole for whole, _ in parts)])
    return [whole + (c in more) for c, (whole, _) in enumerate(parts)]


def of_forest(forest, kind):
    """For each tree of a forest: the feature and the threshold of each node, its children, and the integers
    of each leaf."""
    for estimator in forest.estimators_:
        tree = estimator.tree_
        counts = numpy.rint(tree.value[:, 0, :] * tree.weighted_n_node_samples[:, None]).astype(int).tolist()
        held = {}
        for node in numpy.flatnonzero(tree.children_left < 0).tolist():
            most = counts[node].index(max(counts[node]))
            held[node] = shares(counts[node]) if kind == "soft" else [int(c == most) for c in range(len(counts[node]))]
        yield tree.feature, at_most(tree.threshold), tree.children_left, tree.children_right, held


def at_the_start(model, classes):
    """The scores of XGBoost before the first tree: those of a point when the trees are taken out of the model."""
    learner = model["learner"]
    inside = learner["gradient_booster"]["model"]
    empty = {**inside, "trees": [], "tree_info": [], "iteration_indptr": [0],
             "gbtree_model_param": {**inside["gbtree_model_param"], "num_trees": "0"}}
    booster = xgboost.Booster()
    booster.load_model(bytearray(json.dumps({**model, "learner": {**learner, "gradient_booster": {
        **learner["gradient_booster"], "model": empty}}}).encode()))
    point = numpy.zeros((1, int(learner["learner_model_param"]["num_feature"])), dtype=FLOAT)
    scores = booster.predict(xgboost.DMatrix(point), output_margin=True).ravel()
    return [0.0, *scores.tolist()] if classes == 2 else scores.tolist()


def of_boosted(ensemble, classes):
    """The same for the trees of XGBoost, and one more tree if the scores do not start from zero."""
    model = json.loads(ensemble.get_booster().save_raw("json").decode())
    inside = model["learner"]["gradient_booster"]["model"]
    for tree, c in zip(inside["trees"], [1] * len(inside["trees"]) if classes == 2 else inside["tree_info"]):
        # at a leaf the number of the leaf, at an inner node that of its test
        numbers = numpy.array(tree["split_conditions"], dtype=FLOAT)
        left = numpy.array(tree["left_children"])
        held = {node: [round(float(numbers[node]) * PARTS) if k == c else 0 for k in range(classes)]
                for node in numpy.flatnonzero(left < 0).tolist()}
        yield (numpy.array(tree["split_indices"]), numpy.nextafter(numbers, FLOAT(-numpy.inf)), left,
               numpy.array(tree["right_children"]), held)
    start = at_the_start(model, classes)
    if len(set(start)) > 1:  # the same number for every class changes nothing
        nothing = numpy.array([-1])
        yield nothing, nothing.astype(FLOAT), nothing, nothing, {0: [round(v * PARTS) for v in start]}


def instance_of(trees, features):
    """The increasing thresholds of each feature, and the lists of nodes of the trees."""
    trees = list(trees)
    used = [set() for _ in range(features)]
    for feature, threshold, _, _, held in trees:
        for node in range(len(feature)):
            if node not in held:
                used[feature[node]].add(float(threshold[node]))
    thresholds = [sorted(values) for values in used]
    place = [{value: q for q, value in enumerate(values, 1)} for values in thresholds]
    return thresholds, [
        [{"v": held[node]} if node in held else
         {"f": int(feature[node]), "q": place[feature[node]][float(threshold[node])], "l": int(left[node]),
          "r": int(right[node])} for node in range(len(feature))]
        for feature, threshold, left, right, held in trees]


# ---- the points

def cells_of(thresholds, points):
    """For each point: on each feature, the number of the thresholds below its value."""
    points = points.astype(FLOAT)
    return numpy.stack([numpy.searchsorted(numpy.array(values, dtype=FLOAT), points[:, f], side="left")
                        for f, values in enumerate(thresholds)], axis=1)


def sums_of(trees, cells, classes):
    """For each point the sums of the integers of the leaves that it reaches, one for each class."""
    sums = numpy.zeros((len(cells), classes), dtype=numpy.int64)
    everyone = numpy.arange(len(cells))
    for nodes in trees:
        f, q = (numpy.array([node.get(key, 0) for node in nodes]) for key in "fq")
        left, right = (numpy.array([node.get(key, at) for at, node in enumerate(nodes)]) for key in "lr")
        at = numpy.zeros(len(cells), dtype=int)
        while True:
            after = numpy.where(cells[everyone, f[at]] < q[at], left[at], right[at])  # a leaf stays where it is
            if (after == at).all():
                break
            at = after
        sums += numpy.array([node.get("v", [0] * classes) for node in nodes], dtype=numpy.int64)[at]
    return sums


def of_the_library(ensemble, kind, points, classes):
    """The classes that the library gives to some points. It has no hard vote: this counts the classes of the trees."""
    if kind != "hard":
        return ensemble.predict(points).astype(int)
    votes = numpy.zeros((len(points), classes), dtype=int)
    for tree in ensemble.estimators_:
        votes[numpy.arange(len(points)), tree.predict(points).astype(int)] += 1
    return votes.argmax(axis=1)


def beside(thresholds, x):
    """Points whose features take the values of a row or, three times in four, a value at a threshold of the
    feature, just below it or just above it."""
    generator = numpy.random.RandomState(0)
    points = x[generator.randint(0, len(x), size=POINTS)].astype(FLOAT)
    for f, values in enumerate(thresholds):
        if values:
            at = numpy.array(values, dtype=FLOAT)
            near = numpy.concatenate([numpy.nextafter(at, FLOAT(-numpy.inf)), at, numpy.nextafter(at, FLOAT(numpy.inf))])
            moved = generator.randint(0, 4, size=POINTS) > 0
            points[moved, f] = near[generator.randint(0, len(near), size=int(moved.sum()))]
    return points


def confidence(sums, kind):
    """The share of the votes that goes to the class of each point; for boosted trees the probability that the
    library makes of the scores."""
    if kind == "boosted":
        sums = sums / PARTS
        sums = numpy.exp(sums - sums.max(axis=1, keepdims=True))
    return sums.max(axis=1) / sums.sum(axis=1)


# ---- what the page asks

def whole(value):
    """A value of JSON with its fractions in strings: the program reads no other number than the integers."""
    if isinstance(value, dict):
        return {key: whole(v) for key, v in value.items()}
    return repr(value) if isinstance(value, float) else value


def train(x, y, names, classes, rows, choice):
    """Divides the rows of `x`, trains the ensemble that `choice` describes, and says what the page shows of it.
    `y` has the class of each row, by its place in `classes`; `rows` has the number of each row in the file."""
    global made
    made = None
    x, y, rows = numpy.asarray(x, dtype=float), numpy.asarray(y, dtype=int), numpy.asarray(rows, dtype=int)
    kind, options = choice["kind"], {"max_depth": choice["depth"], "n_estimators": choice["size"], **choice["options"]}
    training, test = divided(y, classes, choice["test"])
    if kind == "boosted":
        ensemble, library = xgboost.XGBClassifier(n_jobs=1, **options), f"XGBoost {xgboost.__version__}"
    else:
        ensemble, library = RandomForestClassifier(**options), f"scikit-learn {sklearn.__version__}"
    ensemble.fit(x[training], y[training])
    trees = of_boosted(ensemble, len(classes)) if kind == "boosted" else of_forest(ensemble, kind)
    thresholds, trees = instance_of(trees, x.shape[1])

    cells = cells_of(thresholds, x)
    sums = sums_of(trees, cells, len(classes))
    found = sums.argmax(axis=1)
    points = beside(thresholds, x)
    others = [int((mine != of_the_library(ensemble, kind, them, len(classes))).sum()) for mine, them in (
        (found, x), (sums_of(trees, cells_of(thresholds, points), len(classes)).argmax(axis=1), points))]

    model = {"vote": kind, "features": names, "classes": classes,
             "thresholds": [[exact(t) for t in values] for values in thresholds], "trees": trees}
    made = {"x": x, "cells": cells, "rows": rows, "name": choice["name"],
            "trained": json.dumps(whole({"library": library, **choice["said"]}), separators=(",", ":"))}
    right = found == y
    return json.dumps({
        "library": library, "trees": len(trees), "leaves": sum("v" in node for nodes in trees for node in nodes),
        "thresholds": sum(map(len, thresholds)), "training": len(training), "test": test.tolist(),
        "right": [int(right[training].sum()), int(right[test].sum())],
        "classes": found[test].tolist(), "confidence": [round(float(v), 4) for v in confidence(sums[test], kind)],
        "others": others, "points": POINTS, "model": json.dumps(model, separators=(",", ":"))[1:-1]})


def samples(places):
    """The instances of some rows, given by their places in `x`: for each, what its line has before the model and
    after it. The model is the same for all, and `train` has given it."""
    seen = made["x"].astype(FLOAT)
    return json.dumps([(
        f'{{"id":{json.dumps("%s-%d" % (made["name"], made["rows"][i]))},',
        f',"cells":{json.dumps(made["cells"][i].tolist(), separators=(",", ":"))},'
        f'"sample":{json.dumps([exact(v) for v in seen[i]], separators=(",", ":"))},'
        f'"row":{made["rows"][i]},"trained":{made["trained"]}}}\n') for i in places])


def train_from_page(x, y, rows, rest):
    """`train`, with the numbers as the page sends them: `x` one row after the other, and `rest` in JSON."""
    rest = json.loads(rest)
    y = numpy.asarray(y.to_py())
    return train(numpy.asarray(x.to_py()).reshape(len(y), -1), y, rest["names"], rest["classes"],
                 numpy.asarray(rows.to_py()), rest["choice"])
