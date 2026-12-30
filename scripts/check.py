#!/usr/bin/env python3
"""Check the runs of runs/: against the record, against the theory, and one against the other.

    python3 scripts/check.py [--processes 4]

It reads the lines that the program wrote (docs/SPEC.md, section 6), shares no code with the program, and
requires:

1. a run has the line that it had for the paper, byte for byte: its SHA-256 is that of record/. The line of a
   run that ends depends on the budget in one place only, where it says the budget: if this was another one,
   that of the record is put in its place before the comparison. Where the record has the run with another
   budget only, and one of the two stopped, they have certified as many maximal reasons within each number
   of nodes that both have decided;
2. the run has the options of docs/PROTOCOL.md, and M is the number of the thresholds of its instance; it has
   not more questions than nodes; it ended, or it stopped at its budget;
3. a box is a box around the sample; it was found, then a leaf was closed with it, then it was certified,
   within the nodes of the run; when the run ended, every box is certified;
4. a run that stopped has the answer of the exact test for each box that it has not certified, and for no
   other; the questions of the test are at least one for each of these boxes, as many as its extensions by
   one cell for a box that is maximal, and at most as many as all their extensions;
5. the progress of a run that stopped has the marks 1, 2, 5, 10, ... up to its last node; at each mark the
   boxes certified are those that were certified by then, and the boxes held are not fewer than those of the
   end that were found by then, and just as many at a mark that is the last node;
6. with the commitment child first: a box is certified at the node that closes a leaf with it, at most 2M - 2
   nodes after the node that finds it; the first certificate comes within 2M nodes; and a box that has no
   certificate when the run stops was found fewer than 2M - 2 nodes before;
7. no box lies in another box of the run: this is asked of a hundred boxes drawn at random, of all of them if
   they are fewer;
8. the runs of an instance in different orders, with the same budget, have decided as many nodes, and end or
   stop together; when they end they have the same maximal reasons; when they stop, no box that one of them
   knows to be a maximal reason is called not maximal by another, or lies in a box of another (a hundred
   drawn);
9. a run passes through each shorter run of the same instance in the same order: the same marks, and the same
   certificates at the same nodes, for boxes found at the same nodes;
10. the row of the run in runs/runs.jsonl, from which scripts/paper.py makes the numbers of the paper, has the
    counts of the line: they are computed again here in another way.
"""
import argparse
import bisect
import collections
import gzip
import hashlib
import itertools
import json
import multiprocessing
import os
import random
import sys

import numpy as np

import ensembles
from ensembles import ROOT
from run import SCALE, place, rows

DRAWN = 100  # the boxes that are compared with all the others


class Line:
    """The line of a run, read box by box: a run may have hundreds of thousands of boxes."""

    def __init__(self, line):
        text = line.decode()
        at = text.index(',"maximal":[')
        self.head = json.loads(text[:at] + "}")
        at += len(',"maximal":[')
        ends, nodes = [], []
        read = json.JSONDecoder().raw_decode
        while text[at] != "]":
            box, at = read(text, at)
            ends.append(np.array(box["box"], np.int16).reshape(-1, 2))
            nodes.append((box["found"], box["closed"], box["certified"], box.get("exact")))
            at += text[at] == ","
        self.tail = json.loads("{" + text[at + 2:]) if text[at + 1] == "," else {}
        ends = np.array(ends, np.int16)
        self.low, self.high = (ends[:, :, 0], ends[:, :, 1]) if len(ends) else (ends, ends)
        self.nodes = nodes
        self.keys = [low.tobytes() + high.tobytes() for low, high in zip(self.low, self.high)]
        self.ended, self.last = self.head["ended"], self.head["nodes"]

    def maximal(self):
        """The places of the boxes known to be maximal reasons."""
        return [i for i, (_, _, certified, exact) in enumerate(self.nodes) if certified is not None or exact]

    def holds(self, low, high):
        """The places of the boxes that hold a box."""
        return np.flatnonzero(((self.low <= low) & (high <= self.high)).all(1))


def marks(last):
    """1, 2, 5, 10, 20, 50, ... up to the last node of a run."""
    return [n for power in range(len(str(last))) for n in (10 ** power, 2 * 10 ** power, 5 * 10 ** power)
            if n <= last]


def some(places, name):
    """At most DRAWN of these places, drawn by the name of the instance."""
    return places if len(places) <= DRAWN else random.Random(name).sample(places, DRAWN)


def facts_of(line, instance, order, budget):
    """Points 2 to 7 on one run: what is wrong with it."""
    head, nodes, wrong = line.head, line.nodes, []

    def require(true, what):
        if not true:
            wrong.append(what)

    top = np.array([len(t) for t in instance["thresholds"]])  # the last cell of each feature
    cells, m = np.array(instance["cells"]), int(top.sum())
    require(all(head[key] == value for key, value in {
        "instance": instance["id"], "order": order, "oracle": "branch", "memory": True, "budget": budget,
        "M": m}.items()), "not the options of the run, or not the thresholds of the instance")
    require(head["closed_with_reason"] <= head["questions"] <= line.last <= budget, "too many questions or nodes")
    require(line.ended or line.last == budget, "it did not end and did not reach its budget")
    if nodes:
        require(((0 <= line.low) & (line.low <= cells) & (cells <= line.high) & (line.high <= top)).all(),
                "a box that is not a box around the sample")
    require(len(set(line.keys)) == len(nodes), "a box twice")

    certified = sorted(c for _, _, c, _ in nodes if c is not None)
    for found, closed, certificate, exact in nodes:
        require(1 <= found <= line.last and (closed is None or found <= closed <= line.last),
                "a box found or closed outside the nodes of the run")
        require(certificate is None or closed is not None and closed <= certificate <= line.last,
                "a box certified before a leaf is closed with it, or after the run")
        require((exact is None) == (line.ended or certificate is not None),
                "not one answer of the exact test for each box with no certificate after a stop")
    if line.ended:
        require(len(certified) == len(nodes) and not line.tail, "it ended, and a box has no certificate")
    else:
        sides = (line.low > 0).sum(1) + (line.high < top).sum(1) if nodes else []
        tested = [(int(s), exact) for s, (_, _, _, exact) in zip(sides, nodes) if exact is not None]
        require(sum(s if exact else 1 for s, exact in tested) <= line.tail["exact_questions"]
                <= sum(s for s, _ in tested), "not the questions of an exact test")
        progress, found = line.tail["progress"], sorted(found for found, _, _, _ in nodes)
        require([n for n, _, _ in progress] == marks(line.last), "not the marks of the progress")
        for n, held, done in progress:
            require(done == bisect.bisect_right(certified, n) and max(done, bisect.bisect_right(found, n)) <= held,
                    f"not the boxes held or certified at the mark {n}")
        if progress[-1][0] == line.last:
            require(progress[-1][1:] == [len(nodes), len(certified)], "the last mark is not the end of the run")

    if order == "commitment" and m:
        for found, closed, certificate, _ in nodes:
            if certificate is None:
                require(line.last - found < 2 * m - 2, "a box waits for more than 2M - 2 nodes")
            else:
                require(certificate == closed and certificate - found <= 2 * m - 2,
                        "a box certified after the node that closes with it, or more than 2M - 2 nodes late")
        if line.ended or line.last >= 2 * m:
            require(certified and certified[0] <= 2 * m, "no certificate within 2M nodes")
    for i in some(range(len(nodes)), instance["id"]):
        require(len(line.holds(line.low[i], line.high[i])) == 1, "a box in another")
    return wrong


def counted_again(line, row):
    """Point 10: the counts of a run, computed from its line by other ways than `summary` of
    scripts/run.py. Returns those that the row does not have."""
    line = line if isinstance(line, Line) else Line(line)
    known = [line.nodes[i] for i in line.maximal()]
    done = sorted(certified for _, _, certified, _ in known if certified is not None)
    found = sorted(found for found, _, _, _ in known)
    waits = [certified - found for found, _, certified, _ in known if certified is not None]
    counts = {
        **{key: line.head[key] for key in ("budget", "M", "ended", "nodes", "questions", "closed_with_reason")},
        "exact_questions": line.tail.get("exact_questions"),
        "boxes": len(line.nodes), "maximal": len(known), "certified": len(done),
        "first": min(done, default=None), "last": max(done, default=None),
        "gap": max(b - a for a, b in zip([0] + done, done + [line.last])),
        "certified_at": [bisect.bisect_right(done, n) for n in SCALE],
        "found_at": [bisect.bisect_right(found, n) for n in SCALE],
        "delays": {str(wait): n for wait, n in sorted(collections.Counter(waits).items()) if wait <= 1000},
        "longest": max(waits, default=None)}
    if line.ended:
        # within a hundredth i of the nodes, in whole numbers: 100 c <= i nodes
        hundredths = sorted(-(-100 * certified // line.last) for certified in done)
        counts["certified_by"] = [bisect.bisect_right(hundredths, i) for i in range(101)]
        in_hundredths = collections.Counter((100 * wait + line.last - 1) // line.last for wait in waits)
        counts["waits"] = [in_hundredths[i] for i in range(101)]
    row = {**row, "delays": {str(wait): n for wait, n in row["delays"].items()}}
    return [key for key, value in counts.items() if row.get(key) != value]


def with_the_record(line, row, record):
    """Point 1: how a run is compared with the record, and whether it is the same."""
    for other in record:
        if other["budget"] == row["budget"] or row["ended"] and other["ended"]:
            here, there = (b'"budget":%d,' % r["budget"] for r in (row, other))
            return "bytes", hashlib.sha256(line.replace(here, there, 1)).hexdigest() == other["sha256"]
    for other in record:
        shared = [i for i, n in enumerate(SCALE) if n <= min(row["nodes"], other["nodes"])]
        return "counts", all(row["certified_at"][i] == other["certified_at"][i] for i in shared)
    return "none", True


def in_two_orders(a, b, name):
    """Point 8 on two runs of an instance with the same budget: what is wrong."""
    if (a.ended, a.last) != (b.ended, b.last):
        return ["two orders that do not decide as many nodes, or do not end together"]
    if a.ended:
        return [] if set(a.keys) == set(b.keys) else ["two orders that end with different maximal reasons"]
    wrong = []
    for x, y in ((a, b), (b, a)):
        refused = {key for key, (_, _, _, exact) in zip(y.keys, y.nodes) if exact is False}
        known = x.maximal()
        if any(x.keys[i] in refused for i in known):
            wrong.append("a maximal reason of an order is called not maximal in another")
        if any(y.keys[j] != x.keys[i] for i in some(known, name) for j in y.holds(x.low[i], x.high[i])):
            wrong.append("a maximal reason of an order lies in a box of another")
    return wrong


def one_in_another(short, long):
    """Point 9 on two runs of an instance in the same order: what is wrong."""
    if short.ended:
        return [] if (long.nodes, long.keys) == (short.nodes, short.keys) else ["not the same run"]
    of = dict(zip(long.keys, long.nodes))
    before = [mark for mark in long.tail.get("progress", []) if mark[0] <= short.last]
    known = {short.keys[i]: short.nodes[i] for i in short.maximal()}
    by_then = {key for key, (_, _, certified, _) in of.items() if certified is not None and certified <= short.last}
    same = (long.last > short.last and (long.ended or before == short.tail["progress"])
            and by_then == {key for key, (_, _, certified, _) in known.items() if certified is not None}
            and all(key in of and of[key][0] == found and certified in (None, of[key][2])
                    for key, (found, _, certified, _) in known.items()))
    return [] if same else ["a run that does not pass through a shorter one"]


def check(job):
    """All the points on the runs of one instance: what is wrong, and what was counted."""
    (ensemble, sample), runs, record = job
    instance = json.loads(ensembles.instances(ensemble)[sample - 1])
    wrong, count, read = [], collections.Counter(), {}
    for row in runs:
        of, name = (row["order"], row["budget"]), f"{ensemble} {sample} {row['order']} {row['budget']}"
        with gzip.open(place(row)) as f:
            text = f.read()
        if hashlib.sha256(text).hexdigest() != row["sha256"]:
            wrong.append(f"{name}: not the file of its row")
            continue
        how, same = with_the_record(text, row, record.get(row["order"], []))
        read[of] = line = Line(text)
        faults = facts_of(line, instance, *of) + [f"its row has another {key}" for key in counted_again(line, row)]
        faults += [] if same else ["not the run of the record"]
        wrong += [f"{name}: {fault}" for fault in dict.fromkeys(faults)]
        count.update({"runs": 1, "ended": line.ended, "boxes": len(line.nodes), how: 1,
                      "certified": row["certified"], "maximal": row["maximal"]})
    for (a, x), (b, y) in itertools.combinations(sorted(read.items()), 2):
        if a[0] == b[0]:
            faults, what = one_in_another(x, y), "pairs in one order"
        elif a[1] == b[1]:
            faults, what = in_two_orders(x, y, instance["id"]), "pairs in two orders"
        else:
            continue
        count[what] += 1
        wrong += [f"{ensemble} {sample}, {a[0]} {a[1]} and {b[0]} {b[1]}: {fault}" for fault in faults]
    return wrong, count


def main():
    parser = argparse.ArgumentParser(description="Check the runs of runs/.")
    parser.add_argument("--processes", type=int, default=4)
    args = parser.parse_args()
    runs, record = collections.defaultdict(list), collections.defaultdict(lambda: collections.defaultdict(list))
    for row in rows():
        runs[row["ensemble"], row["sample"]].append(row)
    for row in rows(os.path.join(ROOT, "record", "runs.jsonl.gz")):
        if (row["ensemble"], row["sample"]) in runs:
            record[row["ensemble"], row["sample"]][row["order"]].append(row)
    if not runs:
        sys.exit("no runs in runs/: they are made by scripts/run.py")
    wrong, count = [], collections.Counter()
    with multiprocessing.Pool(args.processes) as pool:
        jobs = ((of, some_runs, dict(record.get(of, {}))) for of, some_runs in runs.items())
        for faults, counted in pool.imap_unordered(check, jobs):
            wrong += faults
            count += counted
    for fault in wrong[:20]:
        print("ERROR", fault)
    print(f"{count['runs']:,} runs of {len(runs):,} instances, {count['ended']:,} of them ended; {count['boxes']:,} boxes, "
          f"{count['maximal']:,} known to be maximal reasons, {count['certified']:,} certified")
    print(f"compared with the record: {count['bytes']:,} byte for byte, {count['counts']:,} by the counts within a budget, "
          f"{count['none']:,} not in it")
    print(f"compared with each other: {count['pairs in two orders']:,} pairs in two orders, "
          f"{count['pairs in one order']:,} pairs of a run and a longer one")
    if wrong:
        sys.exit(f"{len(wrong)} errors")
    print("no error")


if __name__ == "__main__":
    main()
