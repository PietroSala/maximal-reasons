#!/usr/bin/env python3
"""Make the runs of the paper, sample by sample.

    cargo build --release
    python3 scripts/run.py --samples 7

takes sample 1 of every ensemble, then sample 2, and so on, and makes one run of each instance, with the
commitment child first, until it ends or has decided 10,000,000 nodes.

    --orders           the three orders in the place of that one, each to 1,000,000 nodes
    --only NAME ...    some ensembles, or all those of some datasets (scripts/ensembles.py has the names)
    --budget N         another number of nodes
    --processes P      how many runs at a time: 4 if it is not said

What is in runs/ is not run again. Nor is an instance that has ended there within a lower budget: its run
would be the same. So the script can be stopped at any time and started again, with other options too.

The line that the program writes for a run is kept in runs/<order>.<budget>/<ensemble>.<sample>.jsonl.gz.
One line more goes to runs/runs.jsonl, with what the paper needs of the run (`summary` below), the SHA-256
of the line of the program, the seconds and the most memory that the run took. The files of record/ have
the same form.

A run may need some gigabytes. When less than a quarter of the memory of the machine is free no new run
starts; when less than a tenth is, the largest run is stopped, and is made again alone at the end.
"""
import argparse
import gzip
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time

import numpy as np

import ensembles
from ensembles import ROOT, SAMPLES

PROGRAM = os.path.join(ROOT, "target", "release", "maximal-reasons")
RUNS = os.path.join(ROOT, "runs")
ORDERS = ("commitment", "renunciation", "drawn")
# The numbers of nodes at which a run is looked at: from 1 to 10,000,000, twenty for each power of ten.
SCALE = sorted({round(10 ** (i / 20)) for i in range(141)})

HEAD = re.compile(rb'"budget":(\d+),(?:"seed":"\w+",)?"M":(\d+),"ended":(true|false),"nodes":(\d+),'
                  rb'"questions":(\d+),"closed_with_reason":(\d+)')
BOX = re.compile(rb'"found":(\d+),"closed":(?:\d+|null),"certified":(\d+|null)(?:,"exact":(true|false))?\}')


def summary(line):
    """What the paper needs of a run, from the line that the program writes for it.

    A box of the line is a maximal reason, and is known as such, by its certificate or by the exact test
    after the stop. `boxes` counts the boxes, `maximal` the maximal reasons, `certified` those with a
    certificate. `first` and `last` are the nodes of the first and of the last certificate, `gap` the most
    nodes from a certificate to the next one, from the beginning of the run and to its end too.
    `certified_at` and `found_at` say how many maximal reasons are certified, and found, within each number
    of nodes of SCALE. `delays` says how many wait for each number of nodes from the node that finds them to
    the one that certifies them, up to 1,000, and `longest` is the longest wait. When the run ends,
    `certified_by` says how many are certified within each hundredth of its nodes, from 0 to 100, and
    `waits` how many wait for each hundredth of them, rounded up."""
    budget, m, ended, nodes, questions, closed = HEAD.search(line, 0, 2000).groups()
    ended, nodes = ended == b"true", int(nodes)
    boxes = BOX.findall(line)
    if len(boxes) != line.count(b'"box":') or not line.endswith(b"}\n") or line.count(b"\n") != 1:
        raise ValueError("not the line of a run: " + repr(line[:200]))
    exact_questions = re.search(rb'"exact_questions":(\d+)\}\n$', line[-100:])
    found = np.array([int(b[0]) for b in boxes], np.int64)
    certified = np.array([0 if b[1] == b"null" else int(b[1]) for b in boxes], np.int64)
    maximal = np.array([b[1] != b"null" or b[2] == b"true" for b in boxes], bool)
    found, certified = found[maximal], certified[maximal]
    delays, count = np.unique((certified - found)[certified > 0], return_counts=True)
    certificates = np.sort(certified[certified > 0])
    out = {
        "budget": int(budget), "M": int(m), "ended": ended, "nodes": nodes, "questions": int(questions),
        "closed_with_reason": int(closed),
        "exact_questions": int(exact_questions.group(1)) if exact_questions else None,
        "boxes": len(boxes), "maximal": len(found), "certified": len(certificates),
        "first": int(certificates[0]) if len(certificates) else None,
        "last": int(certificates[-1]) if len(certificates) else None,
        "gap": int(np.diff(np.concatenate([[0], certificates, [nodes]])).max()),
        "certified_at": np.searchsorted(certificates, SCALE, "right").tolist(),
        "found_at": np.searchsorted(np.sort(found), SCALE, "right").tolist(),
        "delays": {int(d): int(n) for d, n in zip(delays, count) if d <= 1000},
        "longest": int(delays[-1]) if len(delays) else None,
    }
    if ended:
        hundredths = [nodes * i / 100 for i in range(101)]
        waits = -(-100 * (certified - found) // nodes)
        out["certified_by"] = np.searchsorted(certificates, hundredths, "right").tolist()
        out["waits"] = np.bincount(waits, minlength=101).tolist()
    return out


def rows(path=os.path.join(RUNS, "runs.jsonl")):
    """The lines of a file of runs, compressed or not: none if there is no file."""
    if not os.path.exists(path):
        return []
    with gzip.open(path, "rt") if path.endswith(".gz") else open(path) as f:
        return [json.loads(line) for line in f]


def place(row):
    """The file that holds the line of a run."""
    return os.path.join(
        RUNS, f"{row['order']}.{row['budget']}", f"{row['ensemble']}.{row['sample']:02d}.jsonl.gz")


def free():
    """The part of the memory that is free, in hundredths; or 100 where it is not known."""
    if sys.platform == "darwin":
        said = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True).stdout
        return int(re.search(r"free percentage: (\d+)", said).group(1))
    if os.path.exists("/proc/meminfo"):
        with open("/proc/meminfo") as f:
            kilobytes = dict(re.findall(r"(\w+): +(\d+)", f.read()))
        return 100 * int(kilobytes["MemAvailable"]) // int(kilobytes["MemTotal"])
    return 100


class Run:
    """A run that is going: one process, with its instance and its output in runs/work."""

    def __init__(self, ensemble, sample, order, budget):
        self.job = ensemble, sample, order, budget
        self.name = os.path.join(RUNS, "work", f"{ensemble}.{sample:02d}.{order}.{budget}")
        with open(self.name + ".instance", "w") as f:
            f.write(ensembles.instances(ensemble)[sample - 1])
        command = [PROGRAM, "--order", order, "--oracle", "branch", "--memory", "on", "--budget", str(budget),
                   "--out", self.name + ".run", "--times", self.name + ".times", self.name + ".instance"]
        self.process = subprocess.Popen(command)

    def megabytes(self):
        """The memory that the process has now."""
        said = subprocess.run(["ps", "-o", "rss=", "-p", str(self.process.pid)], capture_output=True, text=True)
        return int(said.stdout.strip() or 0) // 1024

    def ended(self):
        """Whether the process has ended; its exit code is then known, and the most memory that it had."""
        pid, status, used = os.wait4(self.process.pid, os.WNOHANG)
        if pid:
            self.process.returncode = os.waitstatus_to_exitcode(status)
            self.most = used.ru_maxrss // (1_000_000 if sys.platform == "darwin" else 1_000)
        return bool(pid)

    def stop(self):
        self.process.kill()
        self.process.wait()
        self.clean()

    def clean(self):
        for end in (".instance", ".run", ".times"):
            if os.path.exists(self.name + end):
                os.remove(self.name + end)

    def keep(self):
        """Keep the line of the run, and return its row."""
        ensemble, sample, order, _ = self.job
        with open(self.name + ".run", "rb") as f:
            line = f.read()
        with open(self.name + ".times") as f:
            times = json.load(f)
        row = {"ensemble": ensemble, "sample": sample, "order": order, **summary(line),
               "sha256": hashlib.sha256(line).hexdigest(), "seconds": times["seconds"],
               "exact_test_seconds": times["exact_test_seconds"], "megabytes": self.most}
        os.makedirs(os.path.dirname(place(row)), exist_ok=True)
        with open(place(row) + ".part", "wb") as f, gzip.GzipFile("", "wb", 6, f, 0) as compressed:
            compressed.write(line)
        os.replace(place(row) + ".part", place(row))
        self.clean()
        return row


def make(waiting, processes):
    """Make some runs, in their order, and add their rows to runs/runs.jsonl."""
    going, alone, made, memory, looked, told = [], [], 0, 100, 0.0, time.time()
    print(f"{len(waiting)} runs to make", flush=True)
    try:
        while waiting or alone or going:
            if time.time() - looked > 2:
                memory, looked = free(), time.time()
            if memory < 10 and len(going) > 1:
                largest = max(going, key=Run.megabytes)
                largest.stop()
                going.remove(largest)
                alone.append(largest.job)
                print("little memory: stopped, to be made again alone:", *largest.job, flush=True)
                looked = 0.0
            elif waiting and len(going) < processes and (memory >= 25 or not going):
                going.append(Run(*waiting.pop(0)))
                continue
            elif alone and not waiting and not going:
                going.append(Run(*alone.pop()))
            for run in [run for run in going if run.ended()]:
                going.remove(run)
                if run.process.returncode:
                    sys.exit("the program stopped with an error on " + " ".join(map(str, run.job)))
                row = run.keep()
                with open(os.path.join(RUNS, "runs.jsonl"), "ab", buffering=0) as f:  # one write: a whole line
                    f.write(json.dumps(row, separators=(",", ":")).encode() + b"\n")
                made += 1
            if time.time() - told > 60:
                told = time.time()
                print(time.strftime("%H:%M"), f"{made} made, {len(waiting) + len(alone)} to do, now",
                      ", ".join(f"{run.job[0]} {run.job[1]}" for run in going), flush=True)
            time.sleep(0.02)
    finally:
        for run in going:
            run.stop()
    print(f"{made} runs made")


def main():
    parser = argparse.ArgumentParser(description="Make the runs of the paper, sample by sample.")
    parser.add_argument("--samples", type=int, default=1, help="how many samples of each ensemble")
    parser.add_argument("--orders", action="store_true", help="the three orders, to 1,000,000 nodes")
    parser.add_argument("--only", nargs="+", default=[], metavar="NAME", help="some ensembles or datasets")
    parser.add_argument("--budget", type=int, help="the nodes after which a run is stopped")
    parser.add_argument("--processes", type=int, default=4, help="how many runs at a time")
    args = parser.parse_args()
    if not 1 <= args.samples <= SAMPLES:
        sys.exit(f"there are {SAMPLES} samples")
    if not os.path.exists(PROGRAM):
        sys.exit("build the program first: cargo build --release")
    budget = args.budget or (1_000_000 if args.orders else 10_000_000)
    for how in (signal.SIGINT, signal.SIGTERM):
        signal.signal(how, lambda *_: sys.exit("stopped"))
    os.makedirs(os.path.join(RUNS, "work"), exist_ok=True)

    # What is made: the runs with this budget, and those that have ended within it.
    made = {(row["ensemble"], row["sample"], row["order"]) for row in rows()
            if row["budget"] == budget or row["ended"] and row["nodes"] <= budget}
    names = ensembles.chosen(args.only)
    make([(name, sample, order, budget) for sample in range(1, args.samples + 1)
          for order in (ORDERS if args.orders else ORDERS[:1]) for name in names
          if (name, sample, order) not in made], args.processes)


if __name__ == "__main__":
    main()
