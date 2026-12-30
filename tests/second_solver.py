#!/usr/bin/env python3
"""The tests of scripts/second_solver.py, the independent check.

    python3 tests/second_solver.py

It needs PySAT, SciPy and NumPy, as the script does.

1. On the instances of small/, whose maximal reasons are known by exhaustive enumeration, the script accepts
   the right list, and it refuses a wrong one of each kind: a box widened by one cell, a box narrowed by one
   cell, a list without one of its boxes, a maximal box called not maximal. The instances with the hard vote
   are 2,114; the others have small integers in their leaves, which the script reads too.
2. On small ensembles drawn at random, with up to seven classes and with ties, its verdict on every box around
   the sample is that of a brute force over the cell vectors. Three in four have one-hot leaves, as under the
   hard vote; the others have small integers.
3. The script itself, on runs written for the test: what it reads in a run, the lines that it writes, and its
   error when a run says a wrong thing.

With large integers in the leaves, as under the soft vote and in boosted trees, the row of a class is not
written as clauses: an engine keeps it beside the solver, with exact integers. Three more tests are for it.

4. The instances of small/ again, every integer of every leaf multiplied by 2^61 - 1: the classes and the
   maximal reasons are the same, the ties too, and every row is kept by the engine.
5. Small ensembles drawn at random whose leaves hold integers of about seventy bits, a few large numbers and
   the same plus or minus one, so that the sums of two classes are often equal or one unit apart: against the
   same brute force, on every box around the sample.
6. Faults planted in a copy of the script, one at a time, in what the engine can get wrong: a tie on the wrong
   side, levels that count one unit too little or too much, a clause that leaves a tree out, a level that asks
   too much of a leaf, a level not given back when the solver goes back; and a point that is moved too far
   towards the sample. The fifth test, or the script itself, must stop on each of them.

A row of large integers leaves its engine at the first question that is hard for the solver, and from then on
a bound decides it. Tests 4 and 5 are made for the bound too, with a limit that every question passes: on one
instance in forty, and on fewer ensembles, half of them with the small integers of test 2 times 2^61 - 1. So
is test 6, with the faults that a bound, a cut and the passage can have.

The brute force computes the class of a cell vector on real numbers, by the definition of the paper, and
shares no code with the script.
"""
import collections
import gzip
import itertools
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "second_solver.py")
sys.path.insert(0, os.path.dirname(SCRIPT))
import run  # noqa: E402
import second_solver as script  # noqa: E402
import small  # noqa: E402

TOLD = script.TOLD


def verdict(instance, maximal=(), refused=(), lists=()):
    """The counts and the faults of the script, with the point of each fault."""
    count, faults, _, _, _ = script.check(instance, list(maximal), list(refused), list(lists))
    return count, faults, [fault["point"] for fault in faults]


def lies_in(box, other):
    return all(a <= b for a, b in zip(other[0], box[0])) and all(
        a >= b for a, b in zip(other[1], box[1]))


def narrowed(lo, hi, sample):
    """The boxes around the sample with one cell less than the box."""
    for f in range(len(lo)):
        if hi[f] > sample[f]:
            yield lo, hi[:f] + [hi[f] - 1] + hi[f + 1:]
        if lo[f] < sample[f]:
            yield lo[:f] + [lo[f] + 1] + lo[f + 1:], hi


def wrong_lists(instance, boxes, chosen, seen):
    """A wrong list of each kind, from the right one: each must be refused, at its point.

    A wrong box is given alone, as the only box of a run that stopped, and in the list of a run
    that ended, in the place of the right one. In a list of more than forty boxes only the
    first wrong box of each kind is given in the list, and in one of more than a thousand only
    the list without its first box."""
    m = [len(t) for t in instance["thresholds"]]
    everything = list(range(len(boxes)))
    for at in chosen:
        lo, hi = boxes[at]
        others = boxes[:at] + boxes[at + 1:]
        in_list = len(boxes) <= 40 or (at == chosen[0] and len(boxes) <= 1000)
        # widened by one cell: not a reason
        for number, (_, _, elo, ehi) in enumerate(script.extensions(lo, hi, m)):
            assert verdict(instance, [[elo, ehi]])[2] == [1]
            if in_list and (len(boxes) <= 40 or number == 0):
                count, _, points = verdict(instance, others + [[elo, ehi]], [], [everything])
                assert points == [1] and count["complete"] == 0  # point 3 is not made there
            seen["a box widened by one cell"] += 1
        # narrowed by one cell: a reason that is not maximal
        for number, (nlo, nhi) in enumerate(narrowed(lo, hi, instance["cells"])):
            assert set(verdict(instance, [[nlo, nhi]])[2]) == {2}
            # and the script does not refuse it when it is called not maximal
            count, _, points = verdict(instance, [], [[nlo, nhi]])
            assert not points and count["extended"] == 1
            if in_list and (len(boxes) <= 40 or number == 0):
                count, _, points = verdict(instance, others + [[nlo, nhi]], [], [everything])
                assert set(points) == {2, 3} and points.count(3) == 1 and count["complete"] == 0
                count, _, points = verdict(instance, boxes, [[nlo, nhi]])
                assert not points and count["inside"] == 1
            seen["a box narrowed by one cell"] += 1
        # the box called not maximal, alone and beside the right list
        assert verdict(instance, [], [[lo, hi]])[2] == [4]
        seen["a maximal box called not maximal"] += 1
        if in_list:
            assert verdict(instance, boxes, [[lo, hi]])[2] == [4]
        if in_list or at == chosen[0]:
            # the list without the box: the reason that the script returns lies in that box
            count, faults, points = verdict(instance, others, [], [everything[:-1]])
            assert points == [3] and count["complete"] == 0
            found = list(zip(*faults[0]["box"]))
            assert lies_in(found, (lo, hi)) and not any(lies_in(found, other) for other in others)
            seen["a list without one of its boxes"] += 1


def ways(seen, wide, programs):
    """Requires that the rows of the classes were decided as the test says, and takes their counts out."""
    kept, left = seen.pop("rows of an engine"), seen.pop("rows that left it")
    assert kept > 50 if wide else kept == 0
    assert left > 50 if programs else left == 0


def small_instances(factor=1, programs=False):
    """With a factor, every integer of every leaf is multiplied by it: the classes, the ties and
    the maximal reasons stay, and the rows of the classes are kept by the engine. If programs, they
    leave it at the first question, on one instance in forty."""
    seen = collections.Counter()
    script.TOLD = -1 if programs else TOLD
    for family in small.FAMILIES:
        answers = {answer["id"]: answer for answer in small.lines("answers", family)}
        instances = small.lines("instances", family)
        for instance in instances[::40 if programs else 1]:
            for node in itertools.chain(*instance["trees"]):
                if "v" in node:
                    node["v"] = [value * factor for value in node["v"]]
            answer = answers[instance["id"]]
            forest = script.Forest(instance)
            assert forest.cstar == answer["class"]
            boxes = [[[l for l, h in box], [h for l, h in box]] for box in answer["maximal"]]
            count, _, points = verdict(instance, boxes, [], [list(range(len(boxes)))])
            seen["rows of an engine"] += script.Reasons(forest).engines
            seen["rows that left it"] += count["bounded"]
            assert not points and count["reasons"] == len(boxes) and count["complete"] == 1
            assert count["refuted"] == count["extensions"]
            seen["instances"] += 1
            seen["with the hard vote"] += instance["vote"] == "hard"
            seen["maximal reasons"] += len(boxes)
            # the wrong lists: from every box, or from twelve of them when there are more;
            # with a factor, from three
            most = 12 if factor == 1 else 3
            step = max(1, len(boxes) // most)
            wrong_lists(instance, boxes, list(range(0, len(boxes), step))[:most], seen)
    ways(seen, factor > 1, programs)
    title = "small/" + (", every leaf times %d" % factor if factor > 1 else "") + (
        ", by the bound" if programs else "")
    print("%s: %d instances, %d with the hard vote, %d maximal reasons, all accepted" % (
        title, seen.pop("instances"), seen.pop("with the hard vote"), seen.pop("maximal reasons")))
    for kind, times in seen.items():
        print("  refused: %s, %d times" % (kind, times))
    assert len(seen) == 4 and all(seen.values())


def drawn(generator, wide=False):
    """A small ensemble and a sample. One in five is very small: one tree, a feature with no
    threshold, a tree that is one leaf. One in four has small integers in its leaves. If wide,
    all have integers of about seventy bits: three large numbers and zero, plus or minus one."""
    small = generator.random() < 0.2
    features = generator.randint(1, 3) if small else generator.randint(2, 4)
    m = [generator.randint(0 if small else 1, 3) for _ in range(features)]
    classes = generator.randint(2, 7)
    favourite = generator.sample(range(classes), 2)  # two classes get most of the leaves: ties
    one_hot = generator.random() < 0.75 and not wide
    large = [0, 0] + [generator.getrandbits(68) + 2 ** 68 for _ in range(3)] if wide else []

    def tree(depth):
        nodes = []

        def grow(depth):
            at = len(nodes)
            nodes.append(None)
            tested = [f for f in range(features) if m[f]]
            if depth == 0 or not tested or generator.random() < 0.05:
                c = generator.choice(favourite) if generator.random() < 0.5 else (
                    generator.randrange(classes))
                nodes[at] = {"v": [int(k == c) if one_hot else generator.randint(0, 4) + (k == c)
                                   for k in range(classes)]}
                if wide:
                    nodes[at] = {"v": [max(0, generator.choice(large) + generator.choice(
                        (0, 0, 0, 1, -1))) for k in range(classes)]}
            else:
                f = generator.choice(tested)
                nodes[at] = {"f": f, "q": generator.randint(1, m[f])}
                nodes[at]["l"] = grow(depth - 1)
                nodes[at]["r"] = grow(depth - 1)
            return at

        grow(depth)
        return nodes

    sizes = [1, 2, 3, 4] if small else [2, 3, 5, 6, 7, 8, 9, 11, 13, 15, 20]
    trees = [tree(generator.randint(0 if small else 2, 3)) for _ in range(generator.choice(sizes))]
    return {"id": "drawn", "vote": "hard" if one_hot else "soft", "trees": trees,
            "thresholds": [[str(j + 1) for j in range(mf)] for mf in m],
            "cells": [generator.randint(0, mf) for mf in m]}


def brute_force(instance):
    """The class of every cell vector and whether a tie decides it, by the definition of the paper,
    on real numbers: the thresholds of a feature are 1, 2, ..., and the cell k holds k + 1/2."""
    classes, tie = {}, False
    cells = [range(len(t) + 1) for t in instance["thresholds"]]
    for vector in itertools.product(*cells):
        x = [k + 0.5 for k in vector]
        scores = collections.Counter()
        for tree in instance["trees"]:
            node = tree[0]
            while "v" not in node:
                threshold = float(instance["thresholds"][node["f"]][node["q"] - 1])
                node = tree[node["l"]] if x[node["f"]] <= threshold else tree[node["r"]]
            scores.update(dict(enumerate(node["v"])))
        most = max(scores.values())
        winners = sorted(c for c in scores if scores[c] == most)
        classes[vector] = winners[0]
        tie = tie or len(winners) > 1
    return classes, tie


def random_ensembles(number, seed, wide=False, programs=False, quiet=False):
    generator = random.Random(seed)
    seen = collections.Counter()
    script.TOLD = -1 if programs else TOLD
    for at in range(number):
        if programs and at % 2:  # small integers, whose sums are often equal, times a large one
            instance = drawn(generator)
            for node in itertools.chain(*instance["trees"]):
                if "v" in node:
                    node["v"] = [value * (2 ** 61 - 1) for value in node["v"]]
        else:
            instance = drawn(generator, wide)
        classes, tie = brute_force(instance)
        sample = instance["cells"]
        m = [len(t) for t in instance["thresholds"]]
        cstar = classes[tuple(sample)]
        forest = script.Forest(instance)
        assert all(forest.vote(list(vector)) == c for vector, c in classes.items())
        asked = script.Reasons(forest)
        # every box around the sample, and whether it is a reason
        sides = [[(lo, hi) for lo in range(a + 1) for hi in range(a, mf + 1)]
                 for a, mf in zip(sample, m)]
        boxes = [([lo for lo, hi in box], [hi for lo, hi in box])
                 for box in itertools.product(*sides)]
        reason = [all(classes[vector] == cstar for vector in itertools.product(
            *(range(l, h + 1) for l, h in zip(lo, hi)))) for lo, hi in boxes]
        maximal = [reason[i] and not any(reason[j] and j != i and lies_in(boxes[i], boxes[j])
                                         for j in range(len(boxes))) for i in range(len(boxes))]
        for (lo, hi), is_reason, is_maximal in zip(boxes, reason, maximal):
            point = asked.counterexample(lo, hi)
            assert (point is None) == is_reason
            assert is_reason or classes[tuple(point)] != cstar and lies_in([point, point], (lo, hi))
            points = verdict(instance, [[lo, hi]])[2]  # called maximal
            if is_reason and not is_maximal:
                assert points and set(points) == {2}
            else:
                assert points == ([] if is_maximal else [1])
            points = verdict(instance, [], [[lo, hi]])[2]  # called not maximal
            assert points == ([] if is_reason and not is_maximal else [4])
        seen["rows of an engine"] += asked.engines
        seen["rows that left it"] += len(asked.programs)
        answer = [[lo, hi] for (lo, hi), is_maximal in zip(boxes, maximal) if is_maximal]
        everything = list(range(len(answer)))
        count, _, points = verdict(instance, answer, [], [everything])
        assert not points and count["complete"] == 1
        for at in everything:
            others = answer[:at] + answer[at + 1:]
            assert verdict(instance, others, [], [everything[:-1]])[2] == [3]
        seen["ensembles"] += 1
        seen["boxes"] += len(boxes)
        seen["reasons"] += sum(reason)
        seen["maximal reasons"] += len(answer)
        seen["with one-hot leaves"] += instance["vote"] == "hard"
        seen["with %d classes" % len(instance["trees"][0][-1]["v"])] += 1
        seen["with a tie that decides a class"] += tie
        seen["with %s" % ("one maximal reason" if len(answer) == 1 else "more")] += 1
    ways(seen, wide, programs)
    if not quiet:
        title = "Ensembles drawn at random" + (", leaves of seventy bits" if wide else "") + (
            ", by the bound" if programs else "")
        print(title + ": " + ", ".join("%d %s" % (seen[key], key) for key in sorted(
            seen, key=lambda key: (key.startswith("with"), key))))
    assert seen["with a tie that decides a class"] and seen["with 7 classes"] and seen["with more"]


FAULTS = [
    ("a class before that of the sample loses its ties",
     "need = 1 if c > forest.cstar else 0  # the rule of ties", "need = 1  # the rule of ties"),
    ("a class after that of the sample wins its ties",
     "need = 1 if c > forest.cstar else 0  # the rule of ties", "need = 0  # the rule of ties"),
    ("every level counts one unit too little",
     "levels.append([level - distinct[0] for level in distinct])",
     "levels.append([max(level - distinct[0] - 1, 0) for level in distinct])"),
    ("every level counts one unit too much",
     "levels.append([level - distinct[0] for level in distinct])",
     "levels.append([level - distinct[0] + (level > distinct[0]) for level in distinct])"),
    ("the clause of the engine leaves a tree out",
     "zip(self.variables, self.left) if left < len(tree)]",
     "zip(self.variables, self.left) if left < len(tree)][1:]"),
    ("a level asks of the leaf reached more than its advantage",
     "reached = [y for (y, _), d in zip(leaves, advantage) if d >= level]",
     "reached = [y for (y, _), d in zip(leaves, advantage) if d > level]"),
    ("a level is not given back when the solver goes back",
     "            self.left[i] = left\n", "            self.left[i] = min(left, self.left[i])\n"),
    ("a point is moved to where it has the class of the sample",
     "if forest.vote(moved) != forest.cstar:", "if moved != forest.sample:"),
]
# the faults of the class Program, a bound that is too small or a cut that loses a point, and those of
# the passage to it
OF_THE_BOUND = [
    ("a row that leaves its engine is lost",
     "            self.programs.append(Program(self.forest, c, need))\n", ""),
    ("the answer of a solver that its engine has stopped is believed",
     "if row and row.over():", "if row is False:"),
    ("the numbers of the rows on the left are not in the bound",
     "numbers[~part.right].sum() + np.maximum", "np.maximum"),
    ("the bound takes the numbers of a leaf twice",
     "np.subtract.at(value, part.leaf, numbers[part.row])",
     "np.subtract.at(value, part.leaf, 2 * numbers[part.row])"),
    ("the left and the right are exchanged in what a cell gets",
     "np.where(part.right, numbers, -numbers)", "np.where(part.right, -numbers, numbers)"),
    ("the lowest cell of a feature is left out", "max(0, np.cumsum(own).max())",
     "np.cumsum(own).max()"),
    ("a tie is taken for less than what is needed",
     "return most < self.need", "return most <= self.need"),
    ("a leaf that the box reaches is left out",
     "[lo[self.f] < self.q, hi[self.f] >= self.q]", "[lo[self.f] + 1 < self.q, hi[self.f] >= self.q]"),
    ("a cell is lost when a box is cut", "below[f], above[f] = q - 1, q",
     "below[f], above[f] = q - 1, min(q + 1, hi[f])"),
    ("a tree with the same advantage in every leaf is forgotten",
     "self.need -= advantages[0]", "pass"),
]


def planted_faults():
    """Each fault is one replacement in the text of the script. The test of the ensembles with
    large integers must fail on the copy, or the copy must stop by itself."""
    global script
    with open(SCRIPT) as f:
        source = f.read()
    right = script
    try:
        for name, old, new in FAULTS + OF_THE_BOUND:
            assert source.count(old) == 1, name
            script = types.ModuleType("planted")
            script.__file__ = SCRIPT
            exec(compile(source.replace(old, new), SCRIPT, "exec"), script.__dict__)
            programs = (name, old, new) in OF_THE_BOUND
            try:
                random_ensembles(40 if programs else 150, 20261225, True, programs, quiet=True)
            except (AssertionError, RuntimeError, IndexError) as error:
                print("  caught: %s (%s)" % (name, type(error).__name__))
            else:
                raise AssertionError("a planted fault is not caught: " + name)
    finally:
        script = right
    print("Planted faults: %d, each one caught" % len(FAULTS + OF_THE_BOUND))


def runs_of_the_script():
    """The script on runs written by the test, in a folder with a copy of scripts/, one ensemble of five
    samples, and the runs of each sample: the first three have ended, the others have stopped."""
    source = next(i for i in small.lines("instances", "g2-proper") if i["vote"] == "hard"
                  and len(small.maximal_reasons(i)[1]) > 3)
    generator, instances, answers = random.Random(1), [], []
    while len(instances) < 5:
        cells = [generator.randint(0, len(t)) for t in source["thresholds"]]
        instance = {**source, "id": "drawn-%d" % len(instances), "cells": cells}
        maximal = small.maximal_reasons(instance)[1]
        if len(maximal) > 2 and [[cell, cell] for cell in cells] not in maximal:
            instances.append(instance)
            answers.append(maximal)

    def write(folder, wrong):
        shutil.copytree(os.path.join(ROOT, "scripts"), os.path.join(folder, "scripts"),
                        ignore=shutil.ignore_patterns("__pycache__"))
        os.makedirs(os.path.join(folder, "ensembles"))
        with open(os.path.join(folder, "ensembles", "descriptions.jsonl"), "w") as f:
            f.write(json.dumps({"ensemble": "drawn.hard.3.20", "dataset": "drawn", "features": 3}) + "\n")
        with gzip.open(os.path.join(folder, "ensembles", "drawn.hard.3.20.jsonl.gz"), "wt") as f:
            text = lambda keys, instance: json.dumps({key: instance[key] for key in keys}, separators=(",", ":"))
            f.write(text(("vote", "thresholds", "trees"), source) + "\n")
            f.writelines(text(("id", "cells"), instance) + "\n" for instance in instances)
        rows = []
        for sample, (instance, boxes) in enumerate(zip(instances, answers), 1):
            for order in run.ORDERS:
                ended = sample <= 3
                members = [{"box": box, "found": 1, "closed": 1, "certified": 1} for box in boxes]
                if not ended:  # some boxes with the answer of the exact test
                    for member in members[1::2]:
                        member.update(certified=None, exact=True)
                    # the box of the sample, a reason that is not maximal
                    members.append({"box": [[cell, cell] for cell in instance["cells"]], "found": 1,
                                    "closed": None, "certified": None, "exact": wrong == "exact true"})
                    if wrong == "exact false" and sample == 5 and order == "drawn":
                        members[1]["exact"] = False  # a maximal reason
                if wrong == "a short list" and sample == 2:
                    members = members[1:]
                if wrong == "a wide box" and sample == 4:  # with a certificate, and not a reason
                    members[0]["box"] = [[0, len(t)] for t in instance["thresholds"]]
                line = {"instance": instance["id"], "order": order, "oracle": "branch", "memory": True,
                        "budget": 2, "M": sum(map(len, instance["thresholds"])), "ended": ended, "nodes": 2,
                        "questions": 1, "closed_with_reason": 1, "maximal": members}
                if not ended:
                    line.update(progress=[], exact_questions=9)
                line = json.dumps(line, separators=(",", ":")).encode() + b"\n"
                row = {"ensemble": "drawn.hard.3.20", "sample": sample, "order": order, **run.summary(line)}
                path = os.path.join(folder, "runs", os.path.relpath(run.place(row), run.RUNS))
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with gzip.open(path, "wb") as f:
                    f.write(line)
                rows.append(row)
        with open(os.path.join(folder, "runs", "runs.jsonl"), "w") as f:
            f.writelines(json.dumps(row) + "\n" for row in rows)

    def made(folder, *options):
        command = [sys.executable, os.path.join(folder, "scripts", "second_solver.py"), "--processes", "2"]
        done = subprocess.run(command + list(options), capture_output=True, text=True)
        name = "independent-every-box.jsonl" if "--every-box" in options else "independent.jsonl"
        with open(os.path.join(folder, "runs", name)) as f:
            return done, sorted(map(json.loads, f), key=lambda line: line["sample"])

    with tempfile.TemporaryDirectory() as folder:
        write(folder, None)
        done, lines = made(folder)
        assert done.returncode == 0, done.stdout + done.stderr
        assert [line["sample"] for line in lines] == [1, 2, 3, 4, 5]
        for line, boxes in zip(lines, answers):
            ended = line["sample"] <= 3
            asked = len(boxes) if ended else len(boxes[::2])  # those with a certificate
            assert line["asked"] == line["reasons"] == asked and line["extensions"] == line["refuted"] > 0
            assert line["lists"] == line["complete"] == ended and line["refused"] == 0 and not line["faults"]
        done, again = made(folder)  # nothing to check again
        assert done.returncode == 0 and again == lines and "5 instances, 0 to check" in done.stdout
        done, again = made(folder, "--boxes", "1", "--every-box")
        assert done.returncode == 0, done.stdout + done.stderr
        for line, boxes in zip(again, answers):
            assert line["asked"] == line["reasons"] == len(boxes)
            assert line["refused"] == line["inside"] + line["extended"] == (line["sample"] > 3)
    with tempfile.TemporaryDirectory() as folder:
        write(folder, None)
        done, lines = made(folder, "drawn.hard.3.20", "--boxes", "1")
        assert [line["asked"] for line in lines] == [len(boxes) for boxes in answers[:3]] + [1, 1]
    for wrong, point, options in (("exact true", 2, ["--every-box"]), ("exact false", 4, ["--every-box"]),
                                  ("a short list", 3, []), ("a wide box", 1, [])):
        with tempfile.TemporaryDirectory() as folder:
            write(folder, wrong)
            done, lines = made(folder, *options)
            assert done.returncode == 1 and "FAULT" in done.stdout, wrong
            assert {fault["point"] for line in lines for fault in line["faults"]} == {point}, wrong
    print("The script on runs written for the test: its counts, and its error on four wrong runs")


if __name__ == "__main__":
    small_instances()
    random_ensembles(250, seed=20261224)
    runs_of_the_script()
    small_instances(factor=2 ** 61 - 1)
    random_ensembles(150, seed=20261225, wide=True)
    small_instances(factor=2 ** 61 - 1, programs=True)
    random_ensembles(40, seed=20261225, wide=True, programs=True)
    planted_faults()
    print("all the tests passed")
