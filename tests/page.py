#!/usr/bin/env python3
"""The page of web/ against the command line: the same runs, byte for byte.

    python3 tests/page.py                  in Chromium
    python3 tests/page.py webkit firefox   in other browsers

It needs Playwright, with its browsers, and the program compiled by `cargo build --release`. The script
serves the repository to this computer alone, opens the page, and requires

- of the program in the page, asked as the page asks it: the lines of the command line. The runs are those of
  every small instance in the three orders, with both oracles, and of a sample of each of the 891 ensembles,
  up to 1,000 nodes;
- of a run chosen in the form: the boxes, the nodes at which each was found, certified and replaced, and the
  questions, as the trace of the command line has them; the counts on the page, at the end and at other
  nodes; the greatest sum of the trees; and the line, in the file that the page saves;
- of the intervals of the table: the thresholds of the boxes, to about two parts in a million, with the signs of
  the library; and, for every threshold and sample of the 891 ensembles, that the page writes the numbers in
  their order, each sample on its side of every threshold;
- of the vote of the 891 ensembles: that the page knows it from the leaves, and so shows classes, shares or
  numbers to add;
- of the features: that every run begins with all of them shown, and that they are taken away and put back, one
  by one or all together;
- of a run stopped by hand: the line of the run that stops there; and that the stop does not wait for the
  answer to a question that takes many seconds;
- that the replay comes to its end, that an ensemble given as a file is run, and that the page says why when
  the program refuses one;
- that web/maximal_reasons.wasm is what the sources give, if Rust 1.99.0 and its target are installed.
"""
import functools
import hashlib
import http.server
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import threading

from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import ensembles  # noqa: E402

PROGRAM = os.path.join(ROOT, "target", "release", "maximal-reasons")
MODULE = os.path.join(ROOT, "web", "maximal_reasons.wasm")
RUST, TARGET = "1.99.0", "wasm32-unknown-unknown"
FAMILIES = ("fixed", "g1", "g2-proper", "g3-tiny", "stumps")
ORDERS = ("commitment", "renunciation", "drawn")

# The runs chosen in the form: the ensemble, the sample, the order, the most nodes.
CHOSEN = (
    ("running-example", 1, "commitment", 100), ("running-example", 1, "drawn", 1000),
    ("iris.hard.3.20", 1, "commitment", 10000), ("iris.boosted.5.100", 4, "renunciation", 1000),
    ("haberman.soft.4.50", 2, "drawn", 100000), ("lupus.hard.3.20", 1, "commitment", 100000),
    ("pima.boosted.3.20", 1, "renunciation", 1000), ("pima.soft.5.100", 17, "commitment", 10000),
    ("wine-quality-red.boosted.4.20", 9, "commitment", 10000), ("letter.boosted.3.20", 5, "commitment", 1000),
    ("spectf.soft.3.50", 20, "drawn", 1000), ("texture.hard.3.50", 6, "renunciation", 1000),
    ("factors.hard.4.20", 3, "commitment", 1000), ("wine-recognition.soft.3.20", 2, "commitment", 1000),
    ("glass.soft.5.100", 11, "commitment", 1000),
)

# Asks the program for some runs, in the page, and gives the digests of their lines.
ASK = """async runs => {
  const module = await WebAssembly.compile(await (await fetch('maximal_reasons.wasm')).arrayBuffer());
  const one = ({ instance, order, oracle, budget }) => new Promise((done, failed) => {
    const worker = new Worker('worker.js');
    worker.onmessage = async ({ data }) => {
      if (data.failed) failed(new Error(data.failed));
      if (data.going === false) worker.postMessage({ call: 'line', budget });
      if (!data.line) return;
      worker.terminate();
      const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', data.line));
      done([...digest].map(byte => byte.toString(16).padStart(2, '0')).join(''));
    };
    worker.postMessage({ call: 'start', module, instance, order, oracle, budget });
  });
  const digests = [];
  const turn = async () => {
    for (let at; (at = digests.length) < runs.length;) {
      digests.push(null);
      digests[at] = await one(runs[at]);
    }
  };
  await Promise.all([turn(), turn(), turn(), turn()]);
  return digests;
}"""

# Whether the page writes the thresholds and the samples of all the ensembles as it must; how many numbers.
VALUES = """async () => {
  const near = (text, x) => Math.abs(text - x) <= 2.2e-6 * Math.max(1, Math.abs(x));
  let written = 0;
  for (const name of descriptions.keys()) {
    const [model, ...samples] = (await lines(`../ensembles/${name}.jsonl.gz`)).map(line => JSON.parse(line));
    const below = model.vote === 'boosted';
    for (const { cells, sample } of samples) {
      const read = values(model.thresholds, cells, sample, below);
      read.thresholds.forEach((list, j) => {
        const x = Number(read.sample[j]), low = Number(list[cells[j] - 1] ?? -Infinity);
        const high = Number(list[cells[j]] ?? Infinity);
        const right = (below ? low <= x && x < high : low < x && x <= high) && near(x, sample[j])
          && list.length === model.thresholds[j].length
          && list.every((text, q) => near(text, model.thresholds[j][q]) && !(Number(text) <= Number(list[q - 1])));
        if (!right) throw new Error(`${name}, feature ${j}: ${read.sample[j]} among ${list}`);
        written += list.length + 1;
      });
    }
  }
  return written;
}"""

# Whether the page knows the vote of all the ensembles; how many there are of each.
VOTES = """async () => {
  const known = { hard: 0, soft: 0, boosted: 0 };
  for (const name of descriptions.keys()) {
    const [dataset, kind, depth, size] = name.split('.'), choice = { dataset, kind, depth, size, sample: 1 };
    const { vote } = facts(await instance(choice), choice);
    if (vote !== (kind === 'boosted' ? 'sums' : kind)) throw new Error(`${name}: ${vote}`);
    known[kind]++;
  }
  return known;
}"""

# The boxes that the page holds.
BOXES = """() => Array.from({ length: run.boxes }, (_, i) => [
  run.names.map((_, j) => [lo(i, j), hi(i, j)]),
  ...[run.found, run.certified, run.replaced].map(nodes => (nodes[i] === NEVER ? null : nodes[i]))])"""


def command_line(text, order, oracle, budget, trace=False):
    """The lines of the command line on some instances, and the trace if it is asked for."""
    with tempfile.TemporaryDirectory() as folder:
        files = [os.path.join(folder, name) for name in ("instances", "runs", "trace")]
        with open(files[0], "w") as f:
            f.write(text)
        subprocess.run([PROGRAM, "--order", order, "--oracle", oracle, "--budget", str(budget),
                        "--out", files[1]] + (["--trace", files[2]] if trace else []) + files[:1], check=True)
        with open(files[1]) as f:
            lines = f.read().splitlines()
        steps = [json.loads(line) for line in open(files[2])] if trace else []
    return lines, steps


def history(line, steps):
    """What the page must hold: the boxes that no box found before them contains, with their nodes, and the
    questions after each number of nodes."""
    def inside(a, b):
        return all(low <= x and y <= high for (x, y), (low, high) in zip(a, b))
    boxes, held, seen, questions = [], [], set(), [0]
    for step in steps:
        questions.append(questions[-1] + step["asked"])
        if step["rule"] == "reason":
            box = step["outer"]
        elif step["rule"] == "split" and step["kind"] == "commitment":
            box = step["inner"]
        else:
            continue
        if str(box) in seen:
            continue
        seen.add(str(box))
        if any(inside(box, boxes[at][0]) for at in held):
            continue
        for at in [at for at in held if inside(boxes[at][0], box)]:
            boxes[at][3] = step["node"]
            held.remove(at)
        held.append(len(boxes))
        boxes.append([box, step["node"], None, None])
    maximal = {str(m["box"]): m["certified"] for m in json.loads(line)["maximal"]}
    for at in held:
        boxes[at][2] = maximal[str(boxes[at][0])]
    return boxes, questions


def counts(boxes, questions, node):
    """The four counts that the page shows after some nodes."""
    held = [box for box in boxes if box[1] <= node and (box[3] is None or box[3] > node)]
    certified = sum(box[2] is not None and box[2] <= node for box in held)
    return [node, certified, len(held) - certified, questions[node]]


def instance(name, sample):
    if name == "running-example":
        with open(os.path.join(ROOT, "small", "instances", "fixed.jsonl")) as f:
            return f.readline()
    return ensembles.instances(name)[sample - 1]


def ends(text, boosted):
    """The two ends of an interval, as a reader reads it: with the signs of the library, or it is refused."""
    above, below = "≥ " if boosted else "> ", "< " if boosted else "≤ "
    if text == "free":
        return -math.inf, math.inf
    if text.startswith(below):
        return -math.inf, float(text.removeprefix(below))
    if text.startswith(above):
        return float(text.removeprefix(above)), math.inf
    low, high = text.split(" to ")
    return float(low), float(high)


def greatest(name, model):
    """The greatest sum of the leaves that the sample reaches, as the page writes it."""
    sums = [0] * len(next(node["v"] for node in model["trees"][0] if "v" in node))
    for tree in model["trees"]:
        node = tree[0]
        while "v" not in node:
            node = tree[node["l"] if model["cells"][node["f"]] < node["q"] else node["r"]]
        sums = [a + b for a, b in zip(sums, node["v"])]
    if model["vote"] == "soft":
        return f"{100 * max(sums) / sum(sums):.1f}%"
    if model["vote"] == "boosted":
        return f"{max(sums) / 2 ** ensembles.descriptions()[name]['scale_bits']:.3f}".replace("-", "−")
    return str(max(sums))


def table(page, told, model):
    """The rows of the first page of the table: the nodes and the intervals of the first ten boxes."""
    features = page.page.evaluate("view.features")
    rows = [row.locator("td").all_inner_texts() for row in page.page.locator("#rtable tbody tr").all()]
    boxes = sorted(told["maximal"], key=lambda m: m["found"])[:10]
    assert len(rows) == len(boxes)
    for row, box in zip(rows, boxes):
        assert row[1:3] == [f"{box['found']:,}", "not yet" if box["certified"] is None else f"{box['certified']:,}"]
        for text, f in zip(row[3:], features):
            (low, high), values = box["box"][f], [-math.inf, *map(float, model["thresholds"][f]), math.inf]
            read = ends(text, model.get("vote") == "boosted")
            assert all(a == b or abs(a - b) <= 2.2e-6 * max(1, abs(b))
                       for a, b in zip(read, (values[low], values[high + 1]))), (row, box)
        if len(features) < len(model["thresholds"]):
            bounded = sum(box["box"][f] != [0, len(t)] for f, t in enumerate(model["thresholds"]))
            assert int(row[-1]) == bounded - sum(text != "free" for text in row[3:-1])


class Page:
    def __init__(self, page):
        self.page = page
        self.errors = []
        page.on("pageerror", lambda error: self.errors.append(str(error)))

    def rest(self):
        """Waits for the end of the run, and of its drawing."""
        self.page.wait_for_function("run && run.state !== 'going' && !run.playing && !waits", timeout=300_000)

    def choose(self, name, sample, order, budget):
        page = self.page
        if name == "running-example":
            page.select_option("#dataset", name)
        else:
            dataset, kind, depth, size = name.rsplit(".", 3)
            page.select_option("#dataset", dataset)
            for box, value in (("kind", kind), ("depth", depth), ("size", size)):
                page.click(f'#{box} [data-v="{value}"]')
            page.select_option("#sample", str(sample))
        page.evaluate("document.getElementById('g-options').open = true")
        page.check(f"input[name=order][value={order}]")
        page.select_option("#stop", str(budget))
        page.click("#go")

    def open_file(self, text):
        self.page.set_input_files("#file", {"name": "mine.jsonl", "mimeType": "text/plain", "buffer": text.encode()})

    def counts(self):
        return [int(text.replace(",", "")) for text in self.page.locator("#cards b").all_inner_texts()]

    def look(self, part):
        """Moves the cursor to a part of its way, from 0 to 1,000."""
        self.page.evaluate("part => { const at = document.getElementById('at'); at.value = part; at.oninput(); }", part)

    def saved(self):
        with self.page.expect_download(timeout=300_000) as download:
            self.page.click("#save")
        with open(download.value.path()) as f:
            return download.value.suggested_filename, f.read()


def asked_in_the_page(page):
    """The program alone, in the page: every small instance, and a sample of each ensemble."""
    groups = [(f"{family}, {order}, {oracle}", open(os.path.join(ROOT, "small", "instances", family + ".jsonl")).read(),
               order, oracle, 100_000) for family in FAMILIES for order in ORDERS for oracle in ("enumerate", "branch")]
    names = list(ensembles.descriptions())
    for at in range(0, len(names), 99):
        text = "".join(ensembles.instances(name)[(at + place) % ensembles.SAMPLES]
                       for place, name in enumerate(names[at:at + 99]))
        groups.append((f"ensembles from {names[at]}", text, ORDERS[at // 99 % 3], "branch", 1000))
    total = 0
    for name, text, order, oracle, budget in groups:
        lines, _ = command_line(text, order, oracle, budget)
        runs = [{"instance": line, "order": ORDERS.index(order), "oracle": int(oracle == "branch"),
                 "budget": budget} for line in text.splitlines()]
        digests = page.page.evaluate(ASK, runs)
        assert digests == [hashlib.sha256(line.encode()).hexdigest() for line in lines], name
        total += len(lines)
    print(f"  {total} runs asked in the page: the lines of the command line")


def chosen_in_the_form(page):
    for name, sample, order, budget in CHOSEN:
        text, oracle = instance(name, sample), "enumerate" if name == "running-example" else "branch"
        (line,), steps = command_line(text, order, oracle, budget, trace=True)
        boxes, questions = history(line, steps)
        page.choose(name, sample, order, budget)
        page.rest()
        told = json.loads(line)
        assert page.counts() == counts(boxes, questions, told["nodes"]), name
        assert page.page.inner_text("#state").lower() == ("ended" if told["ended"] else "stopped"), name
        assert page.page.evaluate(BOXES) == boxes, name
        table(page, told, json.loads(text))
        page.page.evaluate("document.getElementById('o-trees').open = true")
        page.page.wait_for_function("run.drawnTrees && document.querySelector('#tout .leaf.on')")
        said = page.page.inner_text("#tout .says")
        assert f" are {greatest(name, json.loads(text))} for " in said, (name, said)
        first = said.split(" are ")[1].split(" for ")[1].split(",")[0].removeprefix("class ")
        assert first == page.page.inner_text("#tout .says b"), (name, said)
        draws = random.Random(name)
        for part in [draws.randrange(1000) for _ in range(5)]:
            page.look(part)
            shown = page.counts()
            assert shown == counts(boxes, questions, shown[0]), (name, shown)
        page.look(1000)
        assert page.counts()[0] == told["nodes"], name
        assert page.saved() == (f"{told['instance']}.{order}.jsonl", line + "\n"), name
    print(f"  {len(CHOSEN)} runs chosen in the form: the boxes, the table, the counts at every node tried, the files")


def features_shown(page):
    def seen():
        return page.page.evaluate("[view.features.length, document.querySelectorAll('#view .fn').length, "
                                  "document.querySelectorAll('#rtable th').length]")
    page.choose("fourier.hard.3.20", 1, "commitment", 1000)
    page.rest()
    assert seen() == [76, 76, 79], seen()  # the axes, and the columns of the table after its first three
    page.page.click("#none")
    assert seen() == [0, 0, 4], seen()
    page.page.check('#feats input[value="3"]')
    assert seen() == [1, 1, 5], seen()
    page.page.click("#every")
    page.page.uncheck('#feats input[value="0"]')
    assert seen() == [75, 75, 79], seen()
    page.page.click("#go")
    page.rest()
    assert seen() == [76, 76, 79], seen()
    print("  the features shown: all of them, none, one, all but one, and all again in a new run")


def written(page):
    print(f"  {page.page.evaluate(VALUES):,} thresholds and values of samples, as the page writes them")
    assert page.page.evaluate(VOTES) == dict.fromkeys(("hard", "soft", "boosted"), 297)
    # two thresholds of boosted trees that are one number of 32 bits after the other
    near = page.page.evaluate("values([['0.999999940395355224609375', '1']], [1], null, true).thresholds[0]")
    assert near == ["1", "1.0000001"], near


def by_hand(page):
    page.choose("ring.hard.5.100", 1, "commitment", 1_000_000)
    page.page.wait_for_function("run.nodes > 10000", timeout=300_000)
    page.page.click("#go")
    page.rest()
    nodes = page.counts()[0]
    (line,), _ = command_line(instance("ring.hard.5.100", 1), "commitment", "branch", nodes)
    assert 10_000 < nodes < 1_000_000 and page.saved()[1] == line + "\n"
    assert f"--budget {nodes} " in page.page.inner_text("#cli")

    page.choose("iris.hard.3.20", 1, "commitment", 10_000)
    page.rest()
    page.page.click("#play")
    page.page.wait_for_timeout(1000)
    assert 1 <= page.counts()[0] < 315
    page.rest()
    assert page.counts() == [315, 6, 0, 203]

    mine = json.loads(instance("running-example", 1))
    mine.update(features=["width", "height"], classes=["yes", "no"])
    page.open_file(json.dumps(mine) + "\n")
    page.rest()
    assert page.counts() == [6, 2, 0, 5] and "width" in page.page.inner_text("#one")
    mine["thresholds"][0].reverse()
    page.open_file(json.dumps(mine) + "\n")
    page.rest()
    assert "not in strictly increasing order" in page.page.inner_text("#rout")
    page.open_file("no instance\n")
    page.rest()
    assert "not JSON" in page.page.inner_text("#rout")
    print(f"  a run stopped by hand after {nodes} nodes, the replay, an ensemble in a file, two refused")


def pigeons(holes, doors=8):
    """An ensemble with a question that is long for any search: whether `holes` + 1 pigeons can sit in the holes,
    no two in the same one. The first features are doors: the run closes them, one at each node, before it asks."""
    def sits(pigeon, hole):
        return doors + pigeon * holes + hole

    def tree(weight, *ways):
        """Gives its weight to the second class if some of the features is on its side, "l" or "r"."""
        nodes = []
        for feature, side in ways:
            to = {side: len(nodes) + 1}
            nodes += [{"f": feature, "q": 1, "l": len(nodes) + 2, "r": len(nodes) + 2} | to, {"v": [0, weight]}]
        return nodes + [{"v": [0, 0]}]

    rules = [[(sits(pigeon, hole), "r") for hole in range(holes)] for pigeon in range(holes + 1)]
    rules += [[(sits(one, hole), "l"), (sits(other, hole), "l")]
              for hole in range(holes) for other in range(holes + 1) for one in range(other)]
    features, enough = doors + (holes + 1) * holes, 2 * len(rules)
    trees = [tree(enough, (door, "r")) for door in range(doors)] + [tree(2, *rule) for rule in rules]
    return json.dumps({"id": "pigeons", "vote": "boosted", "thresholds": [["0.5"]] * features,
                       "trees": trees + [[{"v": [enough - 1, 0]}]], "cells": [0] * features,
                       "sample": ["0"] * features}) + "\n"


def long_question(page):
    page.choose("iris.hard.3.20", 1, "commitment", 1000)
    page.rest()
    text = pigeons(9)
    page.open_file(text)
    page.page.wait_for_function("run.nodes === 8 && document.getElementById('state').textContent === "
                                "'at a long question'", timeout=60_000)
    page.page.click("#go")
    page.page.wait_for_function("run.state === 'stopped'", timeout=3000)
    page.rest()
    assert "The question of the next node was long" in page.page.inner_text("#says")
    (line,), _ = command_line(text, "commitment", "branch", 8)
    assert page.counts()[0] == 8 and page.saved()[1] == line + "\n"
    print("  a run stopped at a long question")


def module():
    def said(*command):
        return subprocess.run(command, capture_output=True, text=True).stdout
    if RUST not in said("rustc", "--version") or TARGET not in said("rustup", "target", "list", "--installed"):
        print(f"the module is not compiled again: it takes Rust {RUST} and its target {TARGET}")
        return
    subprocess.run(["cargo", "build", "--release", "--locked", "--offline", "--quiet", "--target", TARGET,
                    "-p", "maximal-reasons-web"], cwd=ROOT, check=True)
    with open(MODULE, "rb") as f, open(os.path.join(ROOT, "target", TARGET, "release", "maximal_reasons_web.wasm"),
                                       "rb") as g:
        assert f.read() == g.read(), "web/maximal_reasons.wasm is not what the sources give"
    print("the module is what the sources give")


def main():
    class Handler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *_):
            pass
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=ROOT))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    module()
    with sync_playwright() as playwright:
        for name in sys.argv[1:] or ["chromium"]:
            browser = getattr(playwright, name).launch()
            print(name, browser.version)
            page = Page(browser.new_page(viewport={"width": 1300, "height": 900}))
            page.page.goto(f"http://127.0.0.1:{server.server_port}/web/")
            page.rest()
            for test in (chosen_in_the_form, features_shown, written, by_hand, long_question, asked_in_the_page):
                test(page)
            assert not page.errors, page.errors
            browser.close()
    print("no fault")


if __name__ == "__main__":
    main()
