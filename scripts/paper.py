#!/usr/bin/env python3
"""Make every number, table and figure of the section on the experiments.

    python3 scripts/paper.py                from the runs of the paper, record/runs.jsonl.gz
    python3 scripts/paper.py --from runs    from those made here, runs/runs.jsonl

writes in the folder paper/ (or in that of --out)

    generated/values.tex          every number of the text that comes from the runs, each with a name
    generated/table-groups.tex    the ensembles by features, size, kind and depth
    generated/table-datasets.tex  the results by dataset
    generated/table-orders.tex    the three orders of the search
    figures/anytime.pdf           the maximal reasons certified against the nodes
    figures/orders.pdf            the same in the three orders

    --budget N     the nodes after which a run is stopped: 10,000,000, or 1,000,000 where no sample is
                   complete at 10,000,000
    --samples K    the first K samples of each dataset, in the place of all those that are complete: a
                   sample is complete when every ensemble has a run of it that ended, or that was stopped
                   by this budget
    --orders K     the same for the three orders, which are compared at 1,000,000 nodes

The text of the paper also says some things in words. The script looks at them, and tells which are not
true of these runs.
"""
import argparse
import collections
import math
import os
import sys

if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0":
    # The fonts in a figure are cut in an order that follows the hash seed of Python. The script starts again
    # with a fixed one: so the same runs give figures with the same bytes.
    os.execve(sys.executable, [sys.executable, *sys.orig_argv[1:]], {**os.environ, "PYTHONHASHSEED": "0"})

import numpy as np

import ensembles
import figures
from ensembles import ROOT, SAMPLES, SIZES
from run import ORDERS, SCALE, rows

ORDERS_BUDGET = 1_000_000
WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
         "seventeen eighteen nineteen twenty").split()
KINDS = {"hard": "hard vote", "soft": "soft vote", "boosted": "boosted trees"}
DEPTHS = (3, 4, 5)
WIDTHS = ((3, 10), (11, 20), (21, 60), (64, 216))  # the datasets, by their number of features
FEATURES = ensembles.features()
CLASSES = {line["dataset"]: len(line["classes"]) for line in ensembles.descriptions().values()}

# An instance is a tuple: dataset, kind, depth, size, sample.
Instance = collections.namedtuple("Instance", "dataset kind depth size sample")


# ---- how a number is written

def number(x):
    return f"{x:,}".replace(",", "{,}")


def half(x):
    """A median of whole numbers: a whole number, or a whole number and a half."""
    return number(int(x)) + ("" if x == int(x) else ".5")


def median(values):
    return half(float(np.median(list(values))))


def at_least(x):
    """A median m of whole numbers, for "half of them have at least m": the whole number not below it says the same."""
    return number(math.ceil(x))


def word(x):
    return WORDS[x] if x <= 20 else number(x)


def percent(part, whole=1):
    return str(math.floor(100 * part / whole + 0.5))


def listed(items):
    return ", ".join(items[:-1]) + " and " + items[-1] if len(items) > 1 else items[0]


def italics(datasets):
    return listed([f"\\emph{{{dataset}}}" for dataset in datasets])


def by_powers(items, what):
    """`a after 1,000 nodes, b after 10,000 and c after 100,000`: the first item says it in full."""
    return listed([what(item, i == 0) + f" {number(10 ** (3 + i))}{' nodes' if i == 0 else ''}"
                   for i, item in enumerate(items)])


# ---- the runs

class Runs:
    """The runs of a file, by instance and order."""

    def __init__(self, path):
        self.of = collections.defaultdict(list)
        for row in rows(path):
            line = ensembles.descriptions()[row["ensemble"]]
            instance = Instance(line["dataset"], line["kind"], line["depth"], line["size"], row["sample"])
            self.of[instance, row["order"]].append(row)

    def run(self, instance, order, budget):
        """The run of an instance that ended within a budget, or that was stopped by it; None if there is
        none."""
        return next((row for row in self.of.get((instance, order), ())
                     if row["budget"] == budget or row["ended"] and row["nodes"] <= budget), None)

    def samples(self, budget, orders):
        """The runs of each sample that is complete, sample by sample, in some orders."""
        for sample in range(1, SAMPLES + 1):
            instances = [Instance(line["dataset"], line["kind"], line["depth"], line["size"], sample)
                         for line in ensembles.descriptions().values()]
            runs = {order: {i: self.run(i, order, budget) for i in instances} for order in orders}
            if any(run is None for of in runs.values() for run in of.values()):
                return
            yield runs


def first_samples(runs, budget, orders, asked):
    """The runs of the samples that are complete, or of as many as are asked, for each order."""
    complete = list(runs.samples(budget, orders))
    count = len(complete) if asked is None else asked
    if not 1 <= count <= len(complete):
        sys.exit(f"{len(complete)} samples are complete at {budget:,} nodes, in the order" +
                 f"{'s' if len(orders) > 1 else ''} {', '.join(orders)}")
    return count, {order: {i: run for sample in complete[:count] for i, run in sample[order].items()}
                   for order in orders}


def at(run, nodes):
    """The maximal reasons certified within a number of nodes."""
    return run["certified_at"][SCALE.index(nodes)]


def ended_within(some, nodes):
    return sum(run["ended"] and run["nodes"] <= nodes for run in some)


def total(some, what):
    return sum(run[what] for run in some)


def middle(some, what):
    return np.median([run[what] for run in some])


# ---- the values: each function gives some, by their names, and what the text says in words of them

def values_of_the_text(C, budget):
    """The runs with the commitment child first. C has the run of each instance."""
    everyone = list(C.values())
    ended = [run for run in everyone if run["ended"]]
    stopped = [run for run in everyone if not run["ended"]]
    powers = [10 ** e for e in range(3, round(math.log10(budget)) + 1)]  # 1,000, ..., the budget
    values, words = {}, {}

    count = max(i.sample for i in C)
    values["limit"], values["limit-plain"] = number(budget), str(budget)
    values["limit-words"] = {10 ** 6: "a million", 10 ** 7: "ten million"}.get(budget, number(budget))
    values["samples"], values["samples-number"] = WORDS[count], str(count)
    values["samples-phrase"] = {1: "the first sample", SAMPLES: "all the twenty samples"}.get(
        count, f"the first {WORDS[count]} samples")
    values["instances"], values["ended"], values["stopped"] = map(number, map(len, (C, ended, stopped)))
    values["ended-pct"] = percent(len(ended), len(C))
    values["M-min"], values["M-max"] = (number(f(run["M"] for run in everyone)) for f in (min, max))

    # the first certificate, which comes within 2M nodes
    first = [run["first"] for run in everyone]
    share = [run["first"] / (2 * run["M"]) for run in everyone]
    assert max(share) <= 1
    values["first-max"], values["first-median"] = number(max(first)), median(first)
    values["first-share-max"] = str(math.ceil(100 * max(share)))
    values["first-share-median"] = str(math.ceil(100 * np.median(share)))
    words["the first certificate comes within a thousand nodes"] = max(first) < 1000

    # the delays, which are at most 2M - 2
    delays = collections.Counter()
    for run in everyone:
        assert run["longest"] <= min(1000, 2 * run["M"] - 2)
        delays.update({int(delay): n for delay, n in run["delays"].items()})
    certified = sum(delays.values())
    assert certified == total(everyone, "certified")
    assert all(run["certified"] == run["maximal"] == run["boxes"] for run in ended)
    values["certified"], values["delay-max"] = number(certified), str(max(delays))
    values["at-once"] = f"{math.floor(1000 * delays[0] / certified) / 10:.1f}"

    # what the stopped runs hold
    held, maximal, proved = (total(stopped, what) for what in ("boxes", "maximal", "certified"))
    values["held"], values["held-uncertified"] = number(held), word(held - proved)
    values["held-uncertified-maximal"] = word(maximal - proved)
    words["no reason without a certificate at the stop is maximal"] = maximal == proved
    words["they are a handful"] = held - proved < 25 and proved > .99 * held
    words["nearly all the maximal reasons are certified at the very node that finds them"] = (
        delays[0] > .99 * certified)

    # how the certificates grow
    growth = [np.median([at(run, p) for run in everyone]) for p in powers]
    values["growth"] = by_powers(growth, lambda x, first: at_least(x) + (
        " maximal reasons after" if first else " after"))
    ratios = [b / a for a, b in zip(growth, growth[1:])]
    values["growth-from"], values["growth-to"] = word(math.floor(min(ratios))), word(math.ceil(max(ratios)))
    last = [at(run, budget) for run in everyone]
    values["last-low"], values["last-high"] = (number(int(np.quantile(last, q))) for q in (.1, .9))
    values["still-finding"] = percent(sum(run["last"] > 0.9 * run["nodes"] for run in stopped), len(stopped))
    words["most of the stopped runs certify in the last tenth of their nodes"] = int(values["still-finding"]) > 50
    values["gap-stopped"] = percent(np.median([run["gap"] / run["nodes"] for run in stopped]))

    # the runs that end: when, with how many maximal reasons, and at which pace
    values["ends"] = by_powers(powers, lambda p, first: percent(ended_within(everyone, p), len(C)) + (
        "\\% of the runs end within" if first else "\\% within"))
    sizes = [run["maximal"] for run in ended]
    values["list-median"], values["list-max"] = median(sizes), number(max(sizes))
    pace = np.array([np.array(run["certified_by"]) / run["maximal"] for run in ended if run["nodes"] >= 1000])
    values["profile-runs"] = number(len(pace))
    for x in (10, 25, 50, 75):
        values[f"profile-{x}"] = percent(np.median(pace[:, x]))
        words[f"at {x}% of the nodes the median part of the maximal reasons is larger"] = (
            np.median(pace[:, x]) > x / 100)
    values["profile-above"] = percent((pace[:, 50] > .5).sum(), len(pace))

    # groups of instances
    part = {}
    for name, test in {
            "few-features": lambda i: FEATURES[i.dataset] <= 10, "many-features": lambda i: FEATURES[i.dataset] >= 64,
            "size-20": lambda i: i.size == 20, "size-100": lambda i: i.size == 100,
            "depth-3": lambda i: i.depth == 3, "depth-5": lambda i: i.depth == 5,
            **{kind: lambda i, kind=kind: i.kind == kind for kind in KINDS}}.items():
        some = [run for i, run in C.items() if test(i)]
        part[name] = ended_within(some, budget) / len(some)
        values[f"{name}-ended"] = percent(ended_within(some, budget), len(some))
        values[f"{name}-certified"] = median(run["certified"] for run in some)
    words["more than half of the runs end with at most ten features, few with 64 or more"] = (
        part["few-features"] > .5 > .1 > part["many-features"])
    words["larger ensembles end less often"] = (
        part["size-20"] > part["size-100"] and part["depth-3"] > part["depth-5"])
    words["the number of the features counts most"] = part["few-features"] - part["many-features"] > max(
        part["size-20"] - part["size-100"], part["depth-3"] - part["depth-5"])
    words["the boosted trees end more often"] = part["boosted"] > max(part["hard"], part["soft"])
    many = [run for i, run in C.items() if FEATURES[i.dataset] >= 64]
    values["many-features-certified"] = at_least(middle(many, "certified"))
    values["many-features-runs"], values["many-features-ended-runs"] = number(len(many)), word(
        sum(run["ended"] for run in many))

    # the stopped runs with at most ten certificates
    poor = {i: run for i, run in C.items() if not run["ended"] and run["certified"] <= 10}
    values["poor"], values["poor-pct"] = number(len(poor)), percent(len(poor), len(stopped))
    values["poor-one"] = word(sum(run["certified"] == 1 for run in poor.values()))
    values["poor-gap"] = percent(np.median([run["gap"] / run["nodes"] for run in poor.values()]))
    # "most of them on": the datasets with the most of them, until these have more than half together, and
    # those with as many as the last one
    of = collections.Counter(i.dataset for i in poor)
    most = sorted(of, key=lambda d: (-of[d], d))
    least = next(of[d] for i, d in enumerate(most) if 2 * sum(of[x] for x in most[:i + 1]) > len(poor))
    values["poor-datasets"], values["poor-most"] = word(len(most)), italics([d for d in most if of[d] >= least])

    # an instance with the two votes, and a forest beside the boosted trees of the same size
    hard = [i for i in C if i.kind == "hard"]
    values["pairs"] = number(len(hard))
    beside = {kind: [C[i._replace(kind=kind)] for i in hard] for kind in ("hard", "soft")}
    for kind, runs in beside.items():
        values[f"pairs-{kind}-ended"] = number(total(runs, "ended"))
    words["under the two votes the runs end as often"] = (
        abs(total(beside["hard"], "ended") - total(beside["soft"], "ended")) < .02 * len(hard))
    words["under the soft vote a run certifies more"] = middle(beside["soft"], "certified") > middle(
        beside["hard"], "certified")
    for name, some in (("two", [i for i in hard if CLASSES[i.dataset] == 2]),
                       ("more", [i for i in hard if CLASSES[i.dataset] > 2])):
        values[f"{name}-pairs"] = number(len(some))
        beside = {short: [C[i._replace(kind=kind)] for i in some]
                  for short, kind in (("forest", "hard"), ("boosted", "boosted"))}
        for short, runs in beside.items():
            values[f"{name}-{short}-ended"] = number(total(runs, "ended"))
            values[f"{name}-{short}-M"] = median(run["M"] for run in runs)
            values[f"{name}-{short}-certified"] = median(run["certified"] for run in runs)
        words[f"with {name} classes the boosted trees end more often"] = (
            total(beside["boosted"], "ended") > total(beside["forest"], "ended"))
        thresholds, reasons = ([middle(beside[short], what) for short in ("forest", "boosted")]
                               for what in ("M", "certified"))
        if name == "two":
            words["with two classes they have fewer thresholds"] = thresholds[0] > thresholds[1]
        else:
            words["with more classes they have more thresholds"] = thresholds[0] < thresholds[1]
            words["with more classes a run on them certifies less"] = reasons[0] > reasons[1]

    # by dataset
    by = {d: [run for i, run in C.items() if i.dataset == d] for d in FEATURES}
    all_end = [d for d, some in by.items() if all(run["ended"] for run in some)]
    none_ends = [d for d, some in by.items() if not any(run["ended"] for run in some)]
    values["all-end"] = (f"On {italics(all_end)} all the runs end" if all_end
                         else "There is no dataset on which all the runs end")
    values["none-end"] = (f"on {italics(none_ends)} none does" if none_ends
                          else "there is no dataset on which none does")
    values["dataset-runs"] = number(len(DEPTHS) * len(SIZES) * count)
    typical = {d: middle(some, "certified") for d, some in by.items()}
    wide = sorted((d for d in FEATURES if FEATURES[d] > 10), key=typical.get)
    values["least-datasets"], values["wide-least-median"] = italics(wide[:3]), half(typical[wide[2]])
    values["wide-most"], values["wide-most-median"] = italics(wide[-1:]), half(typical[wide[-1]])

    # the time and the memory, where they are known
    memory = max(run["megabytes"] or 0 for run in everyone)
    values["hours"] = number(round(sum(run["seconds"] or 0 for run in everyone) / 3600))
    values["gigabytes"] = str(math.ceil(memory / 1000)) if memory else "?"
    words["the memory of the runs is known"] = memory > 0
    return values, words


def values_of_the_orders(O):
    """The three orders, to 1,000,000 nodes. O has, for each order, the run of each instance."""
    same = O["commitment"]
    assert all(same[i][what] == runs[i][what] for runs in O.values() for i in same for what in ("nodes", "ended", "M"))
    stopped, ended = [i for i in same if not same[i]["ended"]], [i for i in same if same[i]["ended"]]
    values, words = {}, {}
    values["orders-samples"] = WORDS[max(i.sample for i in same)]
    values["orders-instances"], values["orders-stopped"], values["orders-ended"] = map(
        number, map(len, (same, stopped, ended)))
    for order, runs in O.items():
        name, some = f"orders-{order[0]}", [runs[i] for i in stopped]
        values[f"{name}-none"] = number(sum(run["certified"] == 0 for run in some))
        values[f"{name}-found-none"] = number(sum(run["maximal"] == 0 for run in some))
        values[f"{name}-median"] = median(run["certified"] for run in some)
        values[f"{name}-found-median"] = median(run["maximal"] for run in some)
        for short, what in (("certified", "certified"), ("found", "maximal"), ("held", "boxes")):
            values[f"{name}-{short}"] = number(total(some, what))
        asked = total(some, "exact_questions")
        values[f"{name}-asked"] = f"{asked / 1e6:.0f}" if asked >= 1e6 else number(asked)
        # in the runs that end: how long the maximal reasons wait, when the first certificate comes, and
        # the part of them that is certified at half of the nodes, all in hundredths
        some = [runs[i] for i in ended]
        waits = np.cumsum(np.sum([run["waits"] for run in some], axis=0))
        values[f"{name}-wait"] = str(int(np.argmax(2 * waits >= waits[-1])))
        values[f"{name}-first"] = percent(np.median([run["first"] / run["nodes"] for run in some]))
        values[f"{name}-half"] = percent(np.mean(
            [run["certified_by"][50] / run["maximal"] for run in some if run["nodes"] >= 1000]))
    values["orders-d-none-pct"] = percent(sum(O["drawn"][i]["certified"] == 0 for i in stopped), len(stopped))
    words["with the commitment child first every stopped run has a certificate, with the renunciation child "
          "first none has"] = (values["orders-c-none"], values["orders-r-none"]) == ("0", number(len(stopped)))
    held, maximal, certified = (total([same[i] for i in stopped], what) for what in ("boxes", "maximal", "certified"))
    values["orders-c-not"], values["orders-c-uncertified"] = word(held - maximal), word(held - certified)
    for order in ORDERS[1:]:
        values[f"orders-{order[0]}-better"] = number(
            sum(O[order][i]["maximal"] > same[i]["maximal"] for i in stopped))
    # the datasets on which the renunciation child first finds more in the boosted trees, and the others
    boosted = [i for i in same if i.kind == "boosted"]
    gain = collections.Counter()
    for i in boosted:
        gain[i.dataset] += O["renunciation"][i]["maximal"] - same[i]["maximal"]
    three = [d for d, _ in gain.most_common(3)]
    values["orders-r-gain"] = italics(three)
    for order in ("renunciation", "commitment"):
        values[f"orders-rest-{order[0]}"] = number(round(np.mean(
            [O[order][i]["maximal"] for i in boosted if i.dataset not in three])))
    return values, words


def values_of_the_check(C):
    """The independent check (scripts/second_solver.py), on the instances of C."""
    name = {(ensembles.name(*i[:4]), i.sample): run for i, run in C.items()}
    asked = [row for row in rows(os.path.join(ROOT, "record", "independent.jsonl.gz"))
             if (row["ensemble"], row["sample"]) in name]
    values = {"second-boxes": number(total(asked, "reasons")), "second-extensions": number(total(asked, "refuted")),
              "second-lists": number(total(asked, "complete")), "second-bounded": number(total(asked, "bounded")),
              "second-hard": number(sum(row["bounded"] > 0 for row in asked))}
    words = {
        "the independent check has seen every instance": len(asked) == len(C),
        "it has seen no shorter run than these": all(
            row["nodes"] >= name[row["ensemble"], row["sample"]]["nodes"] for row in asked),
        "it confirms all that it is asked": all(
            not row["faults"] and row["reasons"] == row["asked"] and row["refuted"] == row["extensions"]
            and row["complete"] == row["lists"] for row in asked)}
    return values, words


# ---- the tables

def tabular(columns, head, blocks, between, wide=False):
    """A table: its columns, its head, and blocks of rows, with a line between two blocks. A wide one fills
    the line of the text, with the space that is left between its columns."""
    name = "tabular*" if wide else "tabular"
    begin = f"\\setlength{{\\tabcolsep}}{{0pt}}\\begin{{{name}}}{{\\linewidth}}" if wide else f"\\begin{{{name}}}"
    left = "@{\\extracolsep{\\fill}}" if wide else "@{}"
    return (f"{begin}{{{left}{columns}@{{}}}}\n\\toprule\n{head}\\midrule\n" + between.join(blocks)
            + f"\\botrule\n\\end{{{name}}}\n")


def row_of(cells):
    return " & ".join(cells) + " \\\\\n"


def share(part, whole):
    """A percentage in a table: 0 is for none, and less than half of 1 is written <1."""
    return "$<$1" if part and percent(part, whole) == "0" else percent(part, whole)


def power(nodes):
    return f"$10^{{{round(math.log10(nodes))}}}$"


def table_groups(C, budget):
    """The runs that end, and the certificates, within the last four powers of ten, for groups of
    instances."""
    marks = [budget // 10 ** e for e in (3, 2, 1, 0)]
    m = len(marks)
    groups = [("", [("All the instances", lambda i: True)]),
              ("Features of the dataset", [(f"{a} to {b}", lambda i, a=a, b=b: a <= FEATURES[i.dataset] <= b)
                                           for a, b in WIDTHS]),
              ("Trees or rounds", [(str(size), lambda i, size=size: i.size == size) for size in SIZES])]
    for kind, title in KINDS.items():
        title = "Boosted trees" if kind == "boosted" else f"Random forests, {title}"
        groups.append((title, [(f"Depth {depth}", lambda i, kind=kind, depth=depth: (i.kind, i.depth) == (kind, depth))
                               for depth in DEPTHS]))
    # A line parts the two halves, from the top rule to the bottom one. The rules of booktabs leave a space above
    # and below them, where such a line would stop: here this space is in the rows, which are higher after a rule
    # and deeper before one, or before another group.
    high, before_rule, before_group = "\\rule{0pt}{8.4pt}", " \\\\[1.7pt]\n", " \\\\[5pt]\n"
    blocks = []
    for title, of in groups:
        rows = []
        if title:
            rows.append(f"\\multicolumn{{{2 + m}}}{{@{{}}l|}}{{\\emph{{{title}}}}}&\\multicolumn{{{m}}}{{c}}{{}}")
        for name, test in of:
            some = [run for i, run in C.items() if test(i)]
            rows.append(" & ".join([name, number(len(some)),
                                    *(share(ended_within(some, p), len(some)) + "\\%" for p in marks),
                                    *(median(at(run, p) for run in some) for p in marks)]))
        blocks.append(" \\\\\n".join(rows))
    return ("\\setlength{\\aboverulesep}{0pt}\\setlength{\\belowrulesep}{0pt}%\n"
            f"\\begin{{tabular}}{{@{{}}l{'r' * (1 + m)}|{'r' * m}@{{}}}}\n\\toprule\n"
            f"{high} & & \\multicolumn{{{m}}}{{c|}}{{Ended within}} & "
            f"\\multicolumn{{{m}}}{{c}}{{Certified within, median}}{before_rule}"
            f"\\cmidrule(lr){{3-{2 + m}}}\\cmidrule(l){{{3 + m}-{2 + 2 * m}}}\n"
            f"{high}Ensembles & Instances & {' & '.join([power(p) for p in marks] * 2)}{before_rule}\\midrule\n"
            f"{high}{before_group.join(blocks)} \\\\[3pt]\n\\bottomrule[.75pt]\n\\end{{tabular}}\n")


def table_datasets(C, budget):
    """The same for each dataset, within the last two powers of ten, for the three kinds."""
    marks = [budget // 10, budget]
    blocks = []
    for a, b in WIDTHS:
        block = ""
        for dataset in sorted(d for d in FEATURES if a <= FEATURES[d] <= b):
            of = [[run for i, run in C.items() if (i.dataset, i.kind) == (dataset, kind)] for kind in KINDS]
            block += row_of([dataset, *(share(ended_within(some, p), len(some)) for some in of for p in marks),
                             *(median(at(run, p) for run in some) for some in of for p in marks)])
        blocks.append(block)
    kinds = " & ".join(f"\\multicolumn{{2}}{{c}}{{{title}}}" for title in ["Hard vote", "Soft vote", "Boosted"] * 2)
    head = (" & \\multicolumn{6}{c}{Ended, \\%} & \\multicolumn{6}{c}{Certified, median} \\\\\n"
            f"\\cmidrule(lr){{2-7}}\\cmidrule(l){{8-13}}\n & {kinds} \\\\\n"
            + row_of(["Dataset", *[power(p) for p in marks] * 6]))
    # more space between two kinds than within one
    return tabular("l" + "@{\\hspace{3pt}\\extracolsep{\\fill}}rr" * 6, head, blocks, "\\midrule\n", wide=True)


def table_orders(O):
    """The medians of the maximal reasons certified and found, in the three orders."""
    same = O["commitment"]

    def row(name, some):
        return row_of([name, number(len(some)), share(sum(same[i]["ended"] for i in some), len(some)),
                       *(median(O[order][i][what] for i in some) for what in ("certified", "maximal")
                         for order in ORDERS)])

    blocks = []
    for kind, title in KINDS.items():
        title = "Boosted trees" if kind == "boosted" else f"Random forests, {title}"
        blocks.append(f"\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\\n" + "".join(
            row(f"{a} to {b} features", [i for i in same if i.kind == kind and a <= FEATURES[i.dataset] <= b])
            for a, b in WIDTHS))
    blocks.append(row("All the instances", list(same)))
    head = (" & & & \\multicolumn{3}{c}{Certified} & \\multicolumn{3}{c}{Found} \\\\\n"
            "\\cmidrule(lr){4-6}\\cmidrule(l){7-9}\nEnsembles & Instances & Ended & C & R & D & C & R & D \\\\\n")
    return tabular("lrrrrrrrr", head, blocks, "\\addlinespace\n")


def main():
    parser = argparse.ArgumentParser(description="Make every number, table and figure of the section.")
    parser.add_argument("--from", choices=("record", "runs"), default="record", dest="source")
    parser.add_argument("--out", default=os.path.join(ROOT, "paper"), help="where to write")
    parser.add_argument("--budget", type=int, help="the nodes after which a run is stopped")
    parser.add_argument("--samples", type=int, help="how many samples of each dataset")
    parser.add_argument("--orders", type=int, help="how many samples for the three orders")
    args = parser.parse_args()
    path = {"record": ("record", "runs.jsonl.gz"), "runs": ("runs", "runs.jsonl")}[args.source]
    runs = Runs(os.path.join(ROOT, *path))
    budget = args.budget or next(
        (b for b in (10_000_000, 1_000_000) if next(runs.samples(b, ORDERS[:1]), None)), 10_000_000)
    if budget not in (10 ** 5, 10 ** 6, 10 ** 7):
        sys.exit("the tables are made for a budget of 100,000, 1,000,000 or 10,000,000 nodes")
    count, of = first_samples(runs, budget, ORDERS[:1], args.samples)
    C = of["commitment"]
    of_orders, O = first_samples(runs, min(ORDERS_BUDGET, budget), ORDERS, args.orders)

    values, words = {}, {}
    for some, said in (values_of_the_text(C, budget), values_of_the_orders(O), values_of_the_check(C)):
        values.update(some)
        words.update(said)
    for folder in ("generated", "figures"):
        os.makedirs(os.path.join(args.out, folder), exist_ok=True)
    note = "Not to be changed by hand.\n"
    for name, text in (("groups", table_groups(C, budget)), ("datasets", table_datasets(C, budget)),
                       ("orders", table_orders(O))):
        with open(os.path.join(args.out, "generated", f"table-{name}.tex"), "w") as f:
            f.write(f"% Made by scripts/paper.py from the runs. {note}{text}")
    with open(os.path.join(args.out, "generated", "values.tex"), "w") as f:
        f.write(f"% Made by scripts/paper.py from the runs of {count} samples to {budget:,} nodes. {note}")
        f.writelines(f"\\defval{{{name}}}{{{value}}}\n" for name, value in sorted(values.items()))
    figures.anytime(os.path.join(args.out, "figures", "anytime.pdf"), [
        (title, [run for i, run in C.items() if i.kind == kind]) for kind, title in
        (("hard", "Forests, hard vote"), ("soft", "Forests, soft vote"), ("boosted", "Boosted trees"))], budget, 1000)
    figures.orders(os.path.join(args.out, "figures", "orders.pdf"), [
        (title, {order: [run for i, run in some.items() if (i.kind == "boosted") == boosted]
                 for order, some in O.items()})
        for title, boosted in (("Random forests", False), ("Boosted trees", True))], min(ORDERS_BUDGET, budget))
    print(f"{count} samples to {budget:,} nodes, {len(C):,} instances; the three orders on {of_orders} samples; "
          f"{len(values)} values, three tables and two figures in {args.out}")
    for what, true in words.items():
        if not true:
            print("NOT TRUE OF THESE RUNS:", what)


if __name__ == "__main__":
    main()
