#!/usr/bin/env python3
"""The ensembles of the paper and their instances.

    python3 scripts/ensembles.py                       the names of the 891 ensembles
    python3 scripts/ensembles.py iris.hard.3.20        its twenty instances, one on each line
    python3 scripts/ensembles.py iris.hard.3.20 7      the one of its sample 7

An ensemble is named by its dataset, its kind, the depth of its trees and its size. The kind is `hard`
or `soft`, a random forest with that vote, or `boosted`; the size is the number of the trees of a
forest, or of the rounds of boosting. An instance is an ensemble with a sample; there are twenty samples
for each ensemble, from 1 to 20.

ensembles/<name>.jsonl.gz holds an ensemble once, on its first line, and then its twenty samples. This
script joins the two parts of an instance, as the program reads it (docs/SPEC.md, section 1).
ensembles/descriptions.jsonl has one line for each ensemble, with what was counted when it was trained.
"""
import functools
import gzip
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOLDER = os.path.join(ROOT, "ensembles")

SIZES = (20, 50, 100)
SAMPLES = 20
# How the ensembles are trained, in the order of the tables: the kind and the depth.
TRAININGS = (("hard", 3), ("soft", 3), ("hard", 4), ("soft", 4), ("hard", 5), ("soft", 5),
             ("boosted", 3), ("boosted", 4), ("boosted", 5))


@functools.cache
def descriptions():
    """What was counted of each ensemble, by its name: by dataset, from the fewest features to the most,
    and then by training and by size."""
    with open(os.path.join(FOLDER, "descriptions.jsonl")) as f:
        return {line["ensemble"]: line for line in map(json.loads, f)}


@functools.cache
def features():
    """The number of the features of each dataset, in the order of the tables."""
    return {line["dataset"]: line["features"] for line in descriptions().values()}


def name(dataset, kind, depth, size):
    return f"{dataset}.{kind}.{depth}.{size}"


def chosen(words):
    """The names of the ensembles that are named by some words: the name of an ensemble, or that of a
    dataset for all its ensembles. With no word, all the ensembles."""
    unknown = [word for word in words if word not in descriptions() and word not in features()]
    if unknown:
        sys.exit("neither an ensemble nor a dataset: " + ", ".join(unknown))
    return [e for e, line in descriptions().items() if not words or e in words or line["dataset"] in words]


def instances(ensemble, folder=FOLDER):
    """The instances of an ensemble, one text for each sample, each of them a line."""
    with gzip.open(os.path.join(folder, ensemble + ".jsonl.gz"), "rt") as f:
        model, *samples = f.read().splitlines()
    lines = []
    for sample in samples:
        # the name of the instance, the ensemble, and then what is of the sample alone
        at = sample.index(',"cells":')
        lines.append(sample[:at] + "," + model[1:-1] + sample[at:] + "\n")
    return lines


def main():
    if len(sys.argv) == 1:
        print("\n".join(descriptions()))
        return
    ensemble, *sample = sys.argv[1:]
    if ensemble not in descriptions() or len(sample) > 1:
        sys.exit("usage: python3 scripts/ensembles.py [ENSEMBLE [SAMPLE]]")
    lines = instances(ensemble)
    if sample:
        if sample[0] not in map(str, range(1, SAMPLES + 1)):
            sys.exit(f"a sample is a number from 1 to {SAMPLES}")
        lines = [lines[int(sample[0]) - 1]]
    sys.stdout.write("".join(lines))


if __name__ == "__main__":
    main()
