#!/usr/bin/env python3
"""Check the small instances: their answers by exhaustive enumeration, and the runs of the program on them.

    cargo build --release
    python3 scripts/small.py

small/instances has 5,429 instances in five families, most of them drawn at random, and small/answers their
maximal reasons. For each instance the script computes the class of every cell vector, by walking each tree;
then every box around the sample, which is a reason if all its cell vectors have the class of the sample; then
the reasons of which no extension by one cell is a reason. The result must be what small/answers holds. This
part shares no code with the program.

Then the program makes the runs of every family in the three orders, with the oracle by enumeration and with
the oracle by branch and bound. Every run must end with the maximal reasons of small/answers; and with the
oracle by enumeration the files of the runs must have the SHA-256 of small/runs.sha256. The two oracles may
return other counterexamples, so the runs of the second are not compared by their bytes.
"""
import hashlib
import itertools
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROGRAM = os.path.join(ROOT, "target", "release", "maximal-reasons")
FAMILIES = ("fixed", "g1", "g2-proper", "g3-tiny", "stumps")
ORDERS = ("commitment", "renunciation", "drawn")


def path(folder, family):
    return os.path.join(ROOT, "small", folder, family + ".jsonl")


def lines(folder, family):
    with open(path(folder, family)) as f:
        return [json.loads(line) for line in f]


def class_of(instance, cells):
    """The least class with the greatest sum of the leaves that the cell vector reaches."""
    score = None
    for nodes in instance["trees"]:
        node = nodes[0]
        while "v" not in node:  # left if the cell is below the threshold number q
            node = nodes[node["l"] if cells[node["f"]] < node["q"] else node["r"]]
        score = node["v"] if score is None else [s + v for s, v in zip(score, node["v"])]
    return 0 if score is None else score.index(max(score))


def maximal_reasons(instance):
    """The class of the sample and its maximal reasons, sorted, by going through everything."""
    sample = instance["cells"]
    last = [len(thresholds) for thresholds in instance["thresholds"]]
    classes = {cells: class_of(instance, cells) for cells in itertools.product(*[range(n + 1) for n in last])}
    of_the_sample = classes[tuple(sample)]

    # every box around the sample: on each feature an interval of cells that holds its cell
    intervals = [[(lo, hi) for lo in range(c + 1) for hi in range(c, n + 1)] for c, n in zip(sample, last)]
    reasons = set()
    for box in itertools.product(*intervals):
        vectors = itertools.product(*[range(lo, hi + 1) for lo, hi in box])
        if all(classes[cells] == of_the_sample for cells in vectors):
            reasons.add(box)

    def extensions(box):
        for f, (lo, hi) in enumerate(box):
            if lo > 0:
                yield box[:f] + ((lo - 1, hi),) + box[f + 1:]
            if hi < last[f]:
                yield box[:f] + ((lo, hi + 1),) + box[f + 1:]

    maximal = [box for box in reasons if not any(e in reasons for e in extensions(box))]
    return of_the_sample, sorted([list(interval) for interval in box] for box in maximal)


def main():
    if not os.path.exists(PROGRAM):
        sys.exit("build the program first: cargo build --release")
    with open(os.path.join(ROOT, "small", "runs.sha256")) as f:
        checksums = {name: digest for digest, name in map(str.split, f)}
    instances = reasons = runs = 0
    for family in FAMILIES:
        answers = {answer["id"]: answer for answer in lines("answers", family)}
        for instance in lines("instances", family):
            of_the_sample, maximal = maximal_reasons(instance)
            answer = answers[instance["id"]]
            if (of_the_sample, maximal) != (answer["class"], answer["maximal"]):
                sys.exit(f"{instance['id']}: small/answers does not hold the result of the enumeration")
            instances += 1
            reasons += len(maximal)
        for order, oracle in itertools.product(ORDERS, ("enumerate", "branch")):
            made = subprocess.run([PROGRAM, "--order", order, "--oracle", oracle, path("instances", family)],
                                  stdout=subprocess.PIPE, check=True).stdout
            name = f"{family}.{order}.jsonl"
            if oracle == "enumerate" and hashlib.sha256(made).hexdigest() != checksums.pop(name):
                sys.exit(f"{name}: not the bytes of small/runs.sha256")
            made = [json.loads(line) for line in made.splitlines()]
            if [run["instance"] for run in made] != list(answers):
                sys.exit(f"{name}: not one run for each instance")
            for run in made:
                found = sorted(m["box"] for m in run["maximal"])
                if not run["ended"] or found != answers[run["instance"]]["maximal"]:
                    sys.exit(f"{run['instance']}, {order}, {oracle}: not the maximal reasons of the enumeration")
                runs += 1
    if checksums:
        sys.exit("files of runs that were not made: " + ", ".join(checksums))
    print(f"{instances:,} instances with {reasons:,} maximal reasons: small/answers holds the result of the enumeration")
    print(f"{runs:,} runs end with these maximal reasons; those with the oracle by enumeration have the bytes of "
          "small/runs.sha256")


if __name__ == "__main__":
    main()
