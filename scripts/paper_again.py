#!/usr/bin/env python3
"""Compute every number and every cell of the tables a second time, and compare.

    python3 scripts/paper_again.py [FOLDER] [--from runs]

FOLDER is where scripts/paper.py has written: paper/ if it is not given. The budget and the samples are those
that its values say. This script shares no code with scripts/paper.py but the names of the ensembles: it reads
the rows of the runs in plain Python, with other ways to count, and says which values and which rows of the
tables are not the same. What a row says of its run is computed a second time by scripts/check.py, from the
line of the run.
"""
import argparse
import collections
import gzip
import json
import math
import os
import re
import statistics
import sys

import ensembles
from ensembles import ROOT, SAMPLES, SIZES

WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
         "seventeen eighteen nineteen twenty").split()
KINDS = ("hard", "soft", "boosted")
ORDERS = ("commitment", "renunciation", "drawn")
# The numbers of nodes of `certified_at` in a row: from 1 to 10,000,000, twenty for each power of ten.
SCALE = sorted({round(10 ** (i / 20)) for i in range(141)})
LINES = ensembles.descriptions()
FEATURES = {line["dataset"]: line["features"] for line in LINES.values()}
CLASSES = {line["dataset"]: len(line["classes"]) for line in LINES.values()}


# ---- how a number is written

def comma(x):
    digits = str(x)
    parts = []
    while len(digits) > 3:
        digits, last = digits[:-3], digits[-3:]
        parts.insert(0, last)
    return "{,}".join([digits] + parts)


def middle(values):
    """The median: of whole numbers, so that twice it is a whole number."""
    twice = round(2 * statistics.median(values))
    return comma(twice // 2) + (".5" if twice % 2 else "")


def not_below(values):
    """The least whole number that is not below the median of some whole numbers."""
    return comma((round(2 * statistics.median(values)) + 1) // 2)


def nearest(part, whole):
    """The nearest percentage of two whole numbers, in whole numbers."""
    return str((200 * part + whole) // (2 * whole))


def of_hundred(x):
    return str(int(100 * x + .5))


def in_words(x):
    return WORDS[x] if x <= 20 else comma(x)


def joined(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def emph(datasets):
    return joined(["\\emph{" + dataset + "}" for dataset in datasets])


def percentile(values, q):
    """The whole part of the q-th percentile, between the two nearest values."""
    values = sorted(values)
    place = q * (len(values) - 1) / 100
    low = int(place)
    high = min(low + 1, len(values) - 1)
    return comma(int(values[low] + (place - low) * (values[high] - values[low]) + 1e-9))


# ---- the runs

def read(source):
    """The rows of the runs, by ensemble, sample and order."""
    path, opened = {"record": (("record", "runs.jsonl.gz"), gzip.open), "runs": (("runs", "runs.jsonl"), open)}[source]
    of = collections.defaultdict(list)
    with opened(os.path.join(ROOT, *path), "rt") as f:
        for text in f:
            row = json.loads(text)
            of[row["ensemble"], row["sample"], row["order"]].append(row)
    return of


def chosen(of, order, samples, budget):
    """For each instance its run, stopped by the budget or ended within it."""
    out = {}
    for sample in range(1, samples + 1):
        for ensemble in LINES:
            for row in sorted(of[ensemble, sample, order], key=lambda row: row["budget"]):
                if row["ended"] and row["nodes"] <= budget or not row["ended"] and row["nodes"] == budget:
                    out[ensemble, sample] = row
                    break
            else:
                sys.exit(f"{ensemble}, sample {sample}, {order}: no run that ended or was stopped at {budget:,} nodes")
    return out


def is_of(what):
    """A test on an instance, given as the name of its ensemble and its sample, from what its line says."""
    return lambda instance: what(LINES[instance[0]])


def certified(row, nodes):
    return row["certified_at"][SCALE.index(nodes)]


def finished(some, nodes):
    return len([row for row in some if row["ended"] and row["nodes"] <= nodes])


# ---- the values

def of_the_text(C, budget, samples):
    everyone = list(C.values())
    done, left = [r for r in everyone if r["ended"]], [r for r in everyone if not r["ended"]]
    powers = [p for p in (10 ** e for e in range(3, 8)) if p <= budget]
    values = {
        "limit": comma(budget), "limit-plain": str(budget), "samples": WORDS[samples], "samples-number": str(samples),
        "limit-words": {10 ** 6: "a million", 10 ** 7: "ten million"}.get(budget, comma(budget)),
        "samples-phrase": "the first sample" if samples == 1 else "all the twenty samples" if samples == SAMPLES
        else "the first " + WORDS[samples] + " samples",
        "instances": comma(33 * 27 * samples), "dataset-runs": comma(9 * samples), "pairs": comma(33 * 9 * samples),
        "ended": comma(len(done)), "stopped": comma(len(left)), "ended-pct": nearest(len(done), len(everyone)),
        "M-min": comma(min(r["M"] for r in everyone)), "M-max": comma(max(r["M"] for r in everyone))}

    firsts, shares = [r["first"] for r in everyone], sorted(r["first"] / (2 * r["M"]) for r in everyone)
    values |= {"first-max": comma(max(firsts)), "first-median": middle(firsts),
               "first-share-max": str(-int(-100 * shares[-1] // 1)),
               "first-share-median": str(-int(-100 * statistics.median(shares) // 1))}
    proofs, at_once = sum(r["certified"] for r in everyone), sum(r["delays"].get("0", 0) for r in everyone)
    tenths = 1000 * at_once // proofs
    values |= {"certified": comma(proofs), "at-once": f"{tenths // 10}.{tenths % 10}",
               "delay-max": str(max(r["longest"] for r in everyone))}
    held, sure, proved = (sum(r[what] for r in left) for what in ("boxes", "maximal", "certified"))
    values |= {"held": comma(held), "held-uncertified": in_words(held - proved),
               "held-uncertified-maximal": in_words(sure - proved)}

    growth = [statistics.median(certified(r, p) for r in everyone) for p in powers]
    values["growth"] = joined([f"{not_below([x])} maximal reasons after 1{{,}}000 nodes" if p == 1000 else
                               f"{not_below([x])} after {comma(p)}" for x, p in zip(growth, powers)])
    values["ends"] = joined([nearest(finished(everyone, p), len(everyone)) + (
        "\\% of the runs end within 1{,}000 nodes" if p == 1000 else f"\\% within {comma(p)}") for p in powers])
    quotients = [b / a for a, b in zip(growth, growth[1:])]
    values |= {"growth-from": in_words(int(min(quotients))), "growth-to": in_words(math.ceil(max(quotients)))}
    values |= {f"last-{name}": percentile([certified(r, budget) for r in everyone], q)
               for name, q in (("low", 10), ("high", 90))}
    values["still-finding"] = nearest(len([r for r in left if 10 * r["last"] > 9 * r["nodes"]]), len(left))
    values["gap-stopped"] = of_hundred(statistics.median(r["gap"] / r["nodes"] for r in left))

    long = [r for r in done if r["nodes"] >= 1000]
    values |= {"profile-runs": comma(len(long)), "list-median": middle([r["maximal"] for r in done]),
               "list-max": comma(max(r["maximal"] for r in done)),
               "profile-above": nearest(len([r for r in long if 2 * r["certified_by"][50] > r["maximal"]]), len(long))}
    for x in (10, 25, 50, 75):
        values[f"profile-{x}"] = of_hundred(statistics.median(r["certified_by"][x] / r["maximal"] for r in long))

    for name, test in {
            "few-features": lambda e: e["features"] < 11, "many-features": lambda e: e["features"] > 63,
            "size-20": lambda e: e["size"] == 20, "size-100": lambda e: e["size"] == 100,
            "depth-3": lambda e: e["depth"] == 3, "depth-5": lambda e: e["depth"] == 5,
            "hard": lambda e: e["kind"] == "hard", "soft": lambda e: e["kind"] == "soft",
            "boosted": lambda e: e["kind"] == "boosted"}.items():
        some = [r for i, r in C.items() if is_of(test)(i)]
        values |= {f"{name}-ended": nearest(finished(some, budget), len(some)),
                   f"{name}-certified": middle([r["certified"] for r in some])}
        if name == "many-features":
            values |= {"many-features-certified": not_below([r["certified"] for r in some]),
                       "many-features-runs": comma(len(some)),
                       "many-features-ended-runs": in_words(finished(some, budget))}

    poor = {i: r for i, r in C.items() if not r["ended"] and r["certified"] < 11}
    most = collections.Counter(LINES[ensemble]["dataset"] for ensemble, _ in poor)
    # the datasets with at least so many of them, for the largest number that gives more than half of them
    enough = max(m for m in most.values() if 2 * sum(n for n in most.values() if n >= m) > len(poor))
    values |= {"poor": comma(len(poor)), "poor-pct": nearest(len(poor), len(left)),
               "poor-one": in_words(len([r for r in poor.values() if r["certified"] == 1])),
               "poor-gap": of_hundred(statistics.median(r["gap"] / r["nodes"] for r in poor.values())),
               "poor-datasets": in_words(len(most)), "poor-most": emph(
                   sorted([d for d in most if most[d] >= enough], key=lambda d: (-most[d], d)))}

    for kind in ("hard", "soft"):
        values[f"pairs-{kind}-ended"] = comma(len([i for i, r in C.items() if r["ended"] and f".{kind}." in i[0]]))
    for name, test in (("two", lambda d: CLASSES[d] == 2), ("more", lambda d: CLASSES[d] != 2)):
        values[f"{name}-pairs"] = comma(9 * samples * len([d for d in CLASSES if test(d)]))
        for beside, kind in (("forest", "hard"), ("boosted", "boosted")):
            some = [r for i, r in C.items() if is_of(lambda e: e["kind"] == kind and test(e["dataset"]))(i)]
            values |= {f"{name}-{beside}-ended": comma(finished(some, budget)),
                       f"{name}-{beside}-M": middle([r["M"] for r in some]),
                       f"{name}-{beside}-certified": middle([r["certified"] for r in some])}

    of = {d: [r for i, r in C.items() if i[0].startswith(d + ".")] for d in FEATURES}
    every, none = [d for d in of if finished(of[d], budget) == 27 * samples], [d for d in of if not finished(of[d], budget)]
    values["all-end"] = f"On {emph(every)} all the runs end" if every else "There is no dataset on which all the runs end"
    values["none-end"] = f"on {emph(none)} none does" if none else "there is no dataset on which none does"
    half = {d: statistics.median(r["certified"] for r in of[d]) for d in of}
    wide = sorted([d for d in of if FEATURES[d] > 10], key=half.get)
    values |= {"least-datasets": emph(wide[:3]), "wide-least-median": middle([half[wide[2]]]),
               "wide-most": emph(wide[-1:]), "wide-most-median": middle([half[wide[-1]]])}
    known = [r["megabytes"] for r in everyone if r["megabytes"]]
    values |= {"hours": comma(round(math.fsum(r["seconds"] for r in everyone if r["seconds"]) / 3600)),
               "gigabytes": str(-(-max(known) // 1000)) if known else "?"}
    return values


def of_the_orders(O, samples):
    same = O["commitment"]
    for runs in O.values():
        assert all((r["nodes"], r["ended"], r["M"]) == (same[i]["nodes"], same[i]["ended"], same[i]["M"])
                   for i, r in runs.items())
    stop, end = [i for i, r in same.items() if not r["ended"]], [i for i, r in same.items() if r["ended"]]
    values = {"orders-samples": WORDS[samples], "orders-instances": comma(891 * samples),
              "orders-stopped": comma(len(stop)), "orders-ended": comma(len(end))}
    for order, runs in O.items():
        some, others, name = [runs[i] for i in stop], [runs[i] for i in end], "orders-" + order[0]
        proofs, found = [r["certified"] for r in some], [r["maximal"] for r in some]
        values |= {f"{name}-none": comma(proofs.count(0)), f"{name}-found-none": comma(found.count(0)),
                   f"{name}-median": middle(proofs), f"{name}-found-median": middle(found),
                   f"{name}-certified": comma(sum(proofs)), f"{name}-found": comma(sum(found)),
                   f"{name}-held": comma(sum(r["boxes"] for r in some))}
        asked = sum(r["exact_questions"] for r in some)
        values[f"{name}-asked"] = str(round(asked / 10 ** 6)) if asked >= 10 ** 6 else comma(asked)
        # the least number of hundredths within which half of the maximal reasons have their certificate
        waits = [sum(r["waits"][i] for r in others) for i in range(101)]
        values[f"{name}-wait"] = str(min(i for i in range(101) if 2 * sum(waits[:i + 1]) >= sum(waits)))
        values[f"{name}-first"] = of_hundred(statistics.median(r["first"] / r["nodes"] for r in others))
        values[f"{name}-half"] = of_hundred(statistics.fmean(
            r["certified_by"][50] / r["maximal"] for r in others if r["nodes"] >= 1000))
    values["orders-d-none-pct"] = nearest(len([i for i in stop if not O["drawn"][i]["certified"]]), len(stop))
    values["orders-c-not"] = in_words(sum(same[i]["boxes"] - same[i]["maximal"] for i in stop))
    values["orders-c-uncertified"] = in_words(sum(same[i]["boxes"] - same[i]["certified"] for i in stop))
    for order in ("renunciation", "drawn"):
        values[f"orders-{order[0]}-better"] = comma(
            len([i for i in stop if O[order][i]["maximal"] > same[i]["maximal"]]))
    found = {order: collections.Counter() for order in ("commitment", "renunciation")}
    for order, by in found.items():
        for i in same:
            if ".boosted." in i[0]:
                by[LINES[i[0]]["dataset"]] += O[order][i]["maximal"]
    three = sorted(FEATURES, key=lambda d: found["commitment"][d] - found["renunciation"][d])[:3]
    values["orders-r-gain"] = emph(three)
    for order, by in found.items():
        values[f"orders-rest-{order[0]}"] = comma(round(
            sum(n for d, n in by.items() if d not in three) / (30 * 9 * samples)))
    return values


def of_the_check(C):
    with gzip.open(os.path.join(ROOT, "record", "independent.jsonl.gz"), "rt") as f:
        asked = [row for row in map(json.loads, f) if (row["ensemble"], row["sample"]) in C]
    columns = {key: [row[key] for row in asked] for key in ("reasons", "refuted", "complete", "bounded")}
    return {"second-boxes": comma(sum(columns["reasons"])), "second-extensions": comma(sum(columns["refuted"])),
            "second-lists": comma(sum(columns["complete"])), "second-bounded": comma(sum(columns["bounded"])),
            "second-hard": comma(len([n for n in columns["bounded"] if n]))}


# ---- the tables

def cells(folder, name):
    """The rows of a table with their cells: those after its first line, without the titles."""
    with open(os.path.join(folder, "generated", f"table-{name}.tex")) as f:
        body = f.read().split("\\midrule", 1)[1].split("\\botrule")[0]
    return [[cell.strip() for cell in re.sub(r"\\\\(\[[^]]*\])?$", "", line).split(" & ")]
            for line in body.splitlines() if " & " in line]


def in_a_table(part, whole):
    """The nearest percentage, but for less than half of 1, which is not none."""
    return "$<$1" if 0 < 200 * part < whole else nearest(part, whole)


def expected(C, O, budget):
    """What the rows of the three tables must be, without their titles."""
    kind = lambda k: lambda e: e["kind"] == k
    ranges = [lambda e, a=a, b=b: a <= e["features"] <= b for a, b in ((3, 10), (11, 20), (21, 60), (64, 216))]
    tests = [lambda e: True, *ranges, *(lambda e, size=size: e["size"] == size for size in SIZES),
             *(lambda e, k=k, d=d: (e["kind"], e["depth"]) == (k, d) for k in KINDS for d in (3, 4, 5))]
    marks, groups = [budget // 1000, budget // 100, budget // 10, budget], []
    for test in tests:
        some = [r for i, r in C.items() if is_of(test)(i)]
        groups.append([comma(len(some)), *(in_a_table(finished(some, p), len(some)) + "\\%" for p in marks),
                       *(middle([certified(r, p) for r in some]) for p in marks)])
    datasets = {}
    for d in FEATURES:
        of = [[C[i] for i in C if i[0].startswith(f"{d}.{k}.")] for k in KINDS]
        datasets[d] = [in_a_table(finished(some, p), len(some)) for some in of for p in marks[2:]] + [
            middle([certified(r, p) for r in some]) for some in of for p in marks[2:]]
    orders = []
    tests = [lambda e, k=k, test=test: kind(k)(e) and test(e) for k in KINDS for test in ranges] + [lambda e: True]
    for test in tests:
        some = [i for i in O["commitment"] if is_of(test)(i)]
        orders.append([comma(len(some)), in_a_table(finished([O["commitment"][i] for i in some], budget), len(some)),
                       *(middle([O[order][i][what] for i in some]) for what in ("certified", "maximal")
                         for order in ORDERS)])
    return groups, datasets, orders


def main():
    parser = argparse.ArgumentParser(description="Compute every number a second time, and compare.")
    parser.add_argument("folder", nargs="?", default=os.path.join(ROOT, "paper"))
    parser.add_argument("--from", choices=("record", "runs"), default="record", dest="source")
    args = parser.parse_args()
    with open(os.path.join(args.folder, "generated", "values.tex")) as f:
        said = dict(re.findall(r"\\defval\{([^}]*)\}\{(.*)\}\n", f.read()))
    budget, samples = int(said["limit-plain"]), int(said["samples-number"])
    of_orders, orders_budget = WORDS.index(said["orders-samples"]), min(budget, 1_000_000)
    of = read(args.source)
    C = chosen(of, "commitment", samples, budget)
    O = {order: chosen(of, order, of_orders, orders_budget) for order in ORDERS}

    values = of_the_text(C, budget, samples) | of_the_orders(O, of_orders) | of_the_check(C)
    wrong = [f"{name}: {said.get(name)} and not {values.get(name)}" for name in sorted({*said, *values})
             if said.get(name) != values.get(name)]
    groups, datasets, orders = expected(C, O, budget)
    seen = 0
    for name, rows in (("groups", groups), ("orders", orders), ("datasets", datasets)):
        table = cells(args.folder, name)
        table = [row for row in table if row[0] in datasets] if name == "datasets" else table[-len(rows):]
        if name == "datasets":
            rows = [datasets[row[0]] for row in table] if len({row[0] for row in table}) == len(datasets) else []
        if len(table) != len(rows):
            wrong.append(f"table-{name}: not its rows")
        for row, mine in zip(table, rows):
            seen += len(mine)
            if row[1:] != mine:
                wrong.append(f"table-{name}, {row[0]}: {row[1:]} and not {mine}")
    for what in wrong:
        print("NOT THE SAME", what)
    print(f"{samples} samples to {budget:,} nodes, the three orders on {of_orders}: {len(values)} values and {seen} cells "
          f"of the tables computed again, " + (f"{len(wrong)} not the same" if wrong else "all the same"))
    sys.exit(bool(wrong))


if __name__ == "__main__":
    main()
