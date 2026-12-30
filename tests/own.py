#!/usr/bin/env python3
"""The page of train/: how it reads a dataset, what it trains, and the file that it makes.

    python3 tests/own.py                           in Chromium
    python3 tests/own.py chromium webkit firefox   in more browsers

It needs Playwright, with its browsers, the program compiled by `cargo build --release`, and the network: the
page takes the libraries from cdn.jsdelivr.net. The script serves the repository to this computer alone, opens
the page, and requires

- of files written in many ways, with holes and with mistakes: the columns, the numbers, the rows left out and
  the words with which the page refuses a file or a choice, which are written below;
- of ensembles trained on iris and on datasets drawn at random, with choices drawn at random: that each line of
  the file is an instance of a row that was ticked, with the numbers of the dataset; that its thresholds, its
  cells and its leaves are as docs/SPEC.md and train/train.py say; that the class which a plain reading of the
  line gives to the sample is the one that the page shows, and that the library gives it too; that the program
  runs the line; and that the counts on the page are those of the dataset;
- of the test part: the rows chosen, or as many rows as the percentage says, in the same share for each class;
- that the browsers make the same files, byte for byte;
- that the page of web/ opens the file and runs it;
- that a training can be stopped, and another one started.
"""
import functools
import hashlib
import http.server
import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
import threading
from decimal import Decimal

from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROGRAM = os.path.join(ROOT, "target", "release", "maximal-reasons")
DATASETS = 24

# A file, and what the page must hold of it: the separator, the decimal sign, whether the first line has names;
# for each column its name, why it is not proposed, and its first numbers; the class column; the rows left out.
READ = {
    "comma": ("a,b,class\n1,2.5,x\n3,4,y\n", [",", ".", True], [["a", "", [1, 3]], ["b", "", [2.5, 4]], ["class", "text", []]], 2, []),
    "excel in Italian": ("\ufeffpeso;città;classe\r\n1,75;Roma;sì\r\n60;\"Bari; centro\";no\r\n0,5;Lodi;sì\r\n", [";", ",", True],
                         [["peso", "", [1.75, 60, .5]], ["città", "text", []], ["classe", "text", []]], 2, []),
    "tab, no names": ("1.5\t2\tA\n3.5\t4\tB\n5\t9\tA\n", ["\t", ".", False], [["x1", "", [1.5, 3.5, 5]], ["x2", "", [2, 4, 9]], ["x3", "text", []]], 2, []),
    "quotes": ('n,v,class\n"a ""b"", c",1,"x\ny"\n"line\nbreak",3,z\nplain,7,z\n', [",", ".", True],
               [["n", "text", []], ["v", "", [1, 3, 7]], ["class", "text", []]], 2, []),
    "holes": ("id,a,b,class\n1,1,?,p\n2,,3,p\n3,5,6,q\n4,7,8\n5,9,10,q\n6,1,2,\n7,3,4,p,9\n8,NA,1,q\n9,2,2,p\n", [",", ".", True],
              [["id", "it counts the rows", [1, 2, 3, None, 5, 6, None, 8, 9]], ["a", "", [1, None, 5, None, 9, 1, None, None, 2]],
               ["b", "", [None, 3, 6, None, 10, 2, None, 1, 2]], ["class", "text", []]], 3, [0, 1, 3, 5, 6, 7]),
    "the class first": ("wine,alcohol,flat\n1,14.2,5\n2,13.1,5\n1,12.9,5\n3,11.5,5\n2,13.3,5\n3,12.2,5\n", [",", ".", True],
                        [["wine", "", [1, 2, 1, 3, 2, 3]], ["alcohol", "", [14.2, 13.1, 12.9, 11.5, 13.3, 12.2]], ["flat", "one value only", [5] * 6]], 0, []),
    "a name twice, a name missing": ("a,a,,class\n1,2,3,x\n2,3,9,y\n9,5,4,x\n", [",", ".", True],
                                     [["a", "", [1, 2, 9]], ["a (2)", "", [2, 3, 5]], ["x3", "", [3, 9, 4]], ["class", "text", []]], 3, []),
    "names that are numbers": ("1,2,class\n.5,-2e1,x\n1e-1,+3,y\n7,8,x\n9,1,y\n", [",", ".", True],
                               [["1", "", [.5, .1, 7, 9]], ["2", "", [-20, 3, 8, 1]], ["class", "text", []]], 2, []),
    "a column with two values in five": ("a,b,class\n1,,x\n4,8,y\n3,7,x\n2,,y\n9,,x\n", [",", ".", True],
                                        [["a", "", [1, 4, 3, 2, 9]], ["b", "mostly empty", [None, 8, 7, None, None]], ["class", "text", []]], 2, []),
    "empty lines, a bar, a bar at the end": ("\n\na|b|class|\n\n1|2|x|\n   \n3|5|y|\n\n", ["|", ".", True],
                                             [["a", "", [1, 3]], ["b", "", [2, 5]], ["class", "text", []], ["x4", "empty", []]], 2, []),
}
# A file that is no dataset, and a word of what the page says.
REFUSED = {"workbook": (b"PK\x03\x04", "not a CSV file"), "empty": (b" \n ", "empty"), "one column": (b"a\n1\n2\n", "one column only"),
           "binary": (b"a,b\n1\0,2\n", "not a text file"), "names only": (b"a,b,class\n", "no rows")}

# The choices of the form that Python writes in another way.
PYTHON = {"max_features": {"all": None}, "bootstrap": {"drawn": True, "same": False}}

HELD = """() => ({
  how: [asked.how.separator, asked.how.decimal, asked.how.header], column: asked.column, out: [...used().out.keys()],
  features: [...asked.features],
  columns: data.columns.map(({ name, why, text, values }) => [name, why, text ? [] : [...values].map(v => (Number.isNaN(v) ? null : v))]) })"""


def as_32_bits(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def plain(line, kind):
    """What a line says, read with no other help than docs/SPEC.md: the values of the sample, its class, and the
    share of the votes that goes to it or, for boosted trees, the probability that XGBoost makes of the sums."""
    instance = json.loads(line)
    classes, thresholds = len(instance["classes"]), [[Decimal(t) for t in values] for values in instance["thresholds"]]
    sample = [Decimal(v) for v in instance["sample"]]
    assert instance["vote"] == kind and all(a < b for values in thresholds for a, b in zip(values, values[1:]))
    assert instance["cells"] == [sum(t < v for t in values) for values, v in zip(thresholds, sample)]
    sums, tests = [0] * classes, set()
    for nodes in instance["trees"]:
        leaves = [node["v"] for node in nodes if "v" in node]
        assert len(leaves) <= 32 and all(len(leaf) == classes and all(type(v) is int for v in leaf) for leaf in leaves)
        assert kind != "hard" or all(sorted(leaf) == [0] * (classes - 1) + [1] for leaf in leaves)
        assert kind != "soft" or all(sum(leaf) == 10 ** 12 and min(leaf) >= 0 for leaf in leaves)
        tests |= {(node["f"], node["q"]) for node in nodes if "f" in node}
        node = nodes[0]
        while "f" in node:
            node = nodes[node["l"] if sample[node["f"]] <= thresholds[node["f"]][node["q"] - 1] else node["r"]]
        sums = [a + b for a, b in zip(sums, node["v"])]
    assert tests == {(f, q) for f, values in enumerate(thresholds) for q in range(1, len(values) + 1)}
    votes = [math.exp((s - max(sums)) / 1e9) for s in sums] if kind == "boosted" else sums
    return instance, [float(v) for v in sample], instance["classes"][sums.index(max(sums))], max(votes) / sum(votes)


def drawn(seed):
    """A dataset drawn at random, as the text of a file, and the choices of an ensemble."""
    rng = random.Random(seed)
    features, classes, rows = rng.randint(2, 6), rng.choice([2, 2, 3, 5]), rng.randint(60, 200)
    centres = [[rng.uniform(-2, 2) for _ in range(features)] for _ in range(classes)]
    table = []
    for i in range(rows):
        c = i % classes if i < 4 * classes else min(int(rng.expovariate(1)), classes - 1)    # some classes are small
        table.append([round(rng.gauss(m, 1), rng.choice([0, 1, 3])) + 0.0 for m in centres[c]] + [f"k{c}"])
    rng.shuffle(table)
    holes = set(rng.sample(range(rows), rng.choice([0, 3])))
    separator, decimal = rng.choice([(",", "."), (";", ","), ("\t", ".")])
    text = separator.join([*(f"f{j}" for j in range(features)), "class"]) + "\n"
    for i, row in enumerate(table):
        fields = ["" if i in holes and j == 0 else str(v).replace(".", decimal) for j, v in enumerate(row[:-1])]
        text += separator.join([*fields, row[-1]]) + "\n"
    kind = ("hard", "soft", "boosted")[seed % 3]
    options = ({"learning_rate": rng.choice([.1, .3, 1]), "reg_lambda": rng.choice([0, 1, 2.5]), "gamma": rng.choice([0, .5]),
                "min_child_weight": rng.choice([0, 1, 3])} if kind == "boosted" else
               {"random_state": rng.randint(0, 999), "max_features": rng.choice(["sqrt", "log2", "all"]),
                "min_samples_leaf": rng.choice([1, 4]), "bootstrap": rng.choice(["drawn", "same"])})
    test = {"rows": sorted(rng.sample(sorted(set(range(rows)) - holes), 12))} if rng.random() < .3 else {
        "percent": rng.choice([10, 25, 50]), "seed": rng.randint(0, 999), "stratified": rng.random() < .6}
    return text, table, holes, {"kind": kind, "depth": rng.randint(1, 5), "size": rng.choice([1, 6, 30]), "options": options, "test": test}


class Page:
    """The page of train/, used as a reader does."""

    def __init__(self, browser, address):
        self.context = browser.new_context(accept_downloads=True)
        self.page, self.errors = self.context.new_page(), []
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.page.goto(address + "train/")

    def open(self, content, name="dataset.csv"):
        self.page.set_input_files("#file", {"name": name, "mimeType": "text/csv", "buffer": content})
        self.page.wait_for_function("$('file').value === '' && (data?.name === '%s' || !data)" % name)

    def choose(self, choice):
        page, test = self.page, choice["test"]
        if "rows" in test:
            page.click("#test [data-v=chosen]")
            page.fill("#rows", ", ".join(str(i + 1) for i in test["rows"]))
        else:
            page.click("#test [data-v=random]")
            page.fill("#percent", str(test["percent"]))
            page.fill("#seed", str(test["seed"]))
            page.set_checked("#stratified", test["stratified"])
        page.click(f"#kind [data-v={choice['kind']}]")
        page.click(f"#depth [data-v='{choice['depth']}']")
        page.fill("#size", str(choice["size"]))
        page.evaluate("$('options').closest('details').open = true")
        for key, value in choice["options"].items():
            (page.select_option if isinstance(value, str) else page.fill)(f"#o-{key}", str(value))

    def train(self):
        assert self.page.inner_text("#why") == "", self.page.inner_text("#why")
        self.page.click("#go")
        self.page.wait_for_function("made && made.state !== 'going'", timeout=180000)
        assert self.page.evaluate("made.state") == "made", self.page.inner_text("#eout")

    def save(self):
        with self.page.expect_download() as download:
            self.page.click("#save")
        with open(download.value.path(), "rb") as f:
            return download.value.suggested_filename, f.read()

    def close(self):
        assert not self.errors, self.errors
        self.context.close()


def reading(page):
    """What the page holds of the files of READ, and what it says of those of REFUSED and of wrong choices."""
    for name, (text, how, columns, column, out) in READ.items():
        page.open(text.encode())
        held = page.page.evaluate(HELD)
        assert held["how"] == how and held["column"] == column and held["out"] == out, (name, held)
        assert [[n, why, values] for n, why, values in held["columns"]] == [
            [n, why, values or ([None] * len(held["columns"][j][2]))] for j, (n, why, values) in enumerate(columns)], (name, held["columns"])
        assert held["features"] == [j for j, (_, why, _) in enumerate(columns) if j != column and not why], (name, held)
        if name == "quotes":
            assert page.page.evaluate("data.rows.map(row => row.fields[0])") == ['a "b", c', "line\nbreak", "plain"]
    for name, encoding in (("utf-16", "utf-16"), ("the old one of Windows", "cp1252")):
        page.open("età;tipo\n1;è\n2;é\n5;è\n9;é\n".encode(encoding))
        assert page.page.evaluate("[data.columns[0].name, ...used().classes]") == ["età", "è", "é"], name
    page.open("".join(["a,class\n", *(f"{i * i},{i % 11}\n" for i in range(44))]).encode())
    assert page.page.evaluate("used().classes") == [str(c) for c in range(11)]
    for name, (content, words) in REFUSED.items():
        page.open(content)
        assert words in page.page.inner_text("#about") and page.page.is_hidden("#asks"), (name, page.page.inner_text("#about"))

    p = page.page
    page.open("".join(["a,b,class\n", *(f"{i * i},{i % 7},{'xyz'[i % 3]}\n" for i in range(30)), "3,4,alone\n"]).encode())
    why = lambda: p.inner_text("#why")
    assert "alone has one row only" in why() and p.is_disabled("#go")
    p.set_checked("#stratified", False)
    assert why() == "" and p.is_enabled("#go")
    for field, value, right, words in (("#percent", "95", "30", "from 1% to 90%"), ("#seed", "1.5", "1", "whole number"), ("#seed", "", "1", "whole number"),
                                       ("#size", "0", "20", "from 1 to 1,000")):
        p.fill(field, value)
        assert words in why(), (field, value, why())
        p.fill(field, right)
        assert why() == ""
    p.click("#test [data-v=chosen]")
    for rows, words, bad in (("", "No row is chosen", ""), ("2-1", "No row is chosen", "from 1 to 31"), ("4, five", "No row is chosen", "five"), ("3, 32", "No row is chosen", "from 1 to 31"),
                             ("31", "All the rows of the class alone", ""), ("5 - 7 9;11,12", "", "")):
        p.fill("#rows", rows)
        assert words in why() and bool(words) == bool(why()) and bad in p.inner_text("#bad-rows"), (rows, why(), p.inner_text("#bad-rows"))
    p.click("#dout [data-row='4']")
    p.click("#dout [data-row='0']")
    assert p.input_value("#rows") == "1, 6-7, 9, 11-12"
    p.select_option("#column", "0")
    assert "31 different" not in why() and p.evaluate("[asked.column, ...asked.features]") == [0, 1]
    page.open("".join(["a,b,c\n", *(f"{i},{i * i % 1009},{i / 7}\n" for i in range(300))]).encode())
    p.select_option("#column", "2")
    assert "300 different values" in why(), why()
    return len(READ) + len(REFUSED) + 5


def made(page, text, table, holes, choice, name="dataset"):
    """Trains one ensemble, saves its file, and requires all that the head of this script says of it."""
    p, test = page.page, choice["test"]
    page.open(text.encode(), f"{name}.csv")
    page.choose(choice)
    page.train()
    said = p.evaluate("({ ...made.trained, model: null, rows: made.before, ticked: [...made.samples] })")
    whole = [i for i in range(len(table)) if i not in holes]
    assert said["rows"] == whole and said["others"] == [0, 0]
    rows = [whole[i] for i in said["test"]]
    assert said["training"] + len(rows) == len(whole) and len(set(rows)) == len(rows)
    if "rows" in test:
        assert rows == test["rows"]
    else:
        assert len(rows) == math.ceil(test["percent"] / 100 * len(whole))
        for c in {row[-1] for row in table} if test["stratified"] else ():
            share = [sum(table[i][-1] == c for i in part) / len(part) for part in (rows, whole)]
            assert abs(share[0] - share[1]) <= 1 / len(rows), (c, share)
    classes = sorted({table[i][-1] for i in whole})
    given = [classes[c] for c in said["classes"]]
    assert said["right"][1] == sum(table[i][-1] == c for i, c in zip(rows, given))
    assert f"{said['right'][1]} of the {len(rows)} row" in p.inner_text("#eout")
    # some more rows, or fewer, than those that the page ticks
    ticked = list(range(min(20, len(rows))))
    assert said["ticked"] == ticked
    for at in (0, len(rows) - 1):
        p.evaluate("at => { view.samples = Math.floor(at / PAGE); filePart(); }", at)
        p.click(f"#fout [data-at='{at}']")
        ticked = sorted(set(ticked) ^ {at})
    file_name, content = page.save() if ticked else (None, b"")
    assert f"{said['right'][1]} of the {len(rows)} row" in p.inner_text("#eout")
    lines = content.decode().splitlines()
    assert len(lines) == len(ticked)
    for line, at in zip(lines, ticked):
        instance, sample, c, share = plain(line, choice["kind"])
        assert instance["row"] == rows[at] + 1 and instance["id"] == f"{name}-{rows[at] + 1}" and instance["classes"] == classes
        assert sample == [as_32_bits(v) for v in table[rows[at]][:-1]] and c == given[at], (at, c, given[at])
        assert abs(share - said["confidence"][at]) < 1e-4, (at, share, said["confidence"][at])
        told = {k: v for k, v in instance["trained"].items() if k not in ("library", "file", "class", "options")}
        assert told == {"kind": choice["kind"], "depth": choice["depth"], "size": choice["size"],
                        "test": {"rows": [i + 1 for i in test["rows"]]} if "rows" in test else test}
        assert all(instance["trained"]["options"][key] == PYTHON.get(key, {}).get(v, str(v) if type(v) is float else v)
                   for key, v in choice["options"].items()), instance["trained"]["options"]
        assert max(sum(1 for node in nodes if "v" in node) for nodes in instance["trees"]) <= 2 ** choice["depth"]
        assert choice["kind"] == "boosted" or len(instance["trees"]) == choice["size"]
    if lines:
        assert file_name == f"{name}.{choice['kind']}.{choice['depth']}.{choice['size']}.jsonl"
        with tempfile.NamedTemporaryFile(suffix=".jsonl") as f:
            f.write(content)
            f.flush()
            runs = subprocess.run([PROGRAM, "--oracle", "branch", "--budget", "50", f.name], capture_output=True, text=True, check=True)
        assert [json.loads(run)["instance"] for run in runs.stdout.splitlines()] == [json.loads(line)["id"] for line in lines]
    return hashlib.sha256(content).hexdigest(), len(lines), rows


def handed(page):
    """The page of web/ opens the file that this page gives it, and runs its first line."""
    with page.context.expect_page() as other:
        page.page.click("#hand")
    other = other.value
    other.wait_for_load_state()
    other.wait_for_function("typeof own !== 'undefined' && own && run?.choice.dataset === 'own' && run.state !== 'going'", timeout=120000)
    name, lines, state = other.evaluate("[own.name, own.lines.length, run.state]")
    assert name == page.page.evaluate("fileName()") and lines == page.page.evaluate("made.samples.size") and state in ("ended", "stopped"), (name, lines, state)
    other.close()


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


def main():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=ROOT))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address, files = f"http://127.0.0.1:{server.server_port}/", {}
    with open(os.path.join(ROOT, "train", "iris.csv")) as f:
        iris = f.read()
    flowers = [[float(v) for v in line.split(",")[:-1]] + [line.split(",")[-1]] for line in iris.splitlines()[1:]]
    with sync_playwright() as playwright:
        for name in sys.argv[1:] or ["chromium"]:
            browser = getattr(playwright, name).launch()
            page = Page(browser, address)
            read = reading(page)
            digests, lines, parts = [], 0, []
            for kind, seed in (("hard", 1), ("soft", 1), ("boosted", 2)):
                options = {"learning_rate": .3} if kind == "boosted" else {"random_state": 1}
                test = {"percent": 30, "seed": seed, "stratified": True}
                digest, n, part = made(page, iris, flowers, set(), {"kind": kind, "depth": 3, "size": 20, "options": options, "test": test}, "iris")
                digests, lines, parts = digests + [digest], lines + n, parts + [part]
                handed(page)
            assert parts[0] == parts[1] != parts[2]    # the same seed, and another one
            for seed in range(DATASETS):
                digest, n, _ = made(page, *drawn(seed))
                digests, lines = digests + [digest], lines + n
            assert files.setdefault("all", digests) == digests, f"{name} makes other files"
            # a training is stopped, and another one goes to its end
            page.page.fill("#size", "1000")
            page.page.click("#kind [data-v=hard]")
            page.page.click("#go")
            page.page.wait_for_timeout(300)
            page.page.click("#go")
            assert page.page.evaluate("made") is None and page.page.is_hidden("#o-ensemble")
            page.page.fill("#size", "2")
            page.train()
            assert page.page.evaluate("made.trained.trees") == 2
            page.close()
            browser.close()
            print(f"{name}: {read} files read, {len(digests)} ensembles trained, {lines} instances, 3 files opened by the other page")
    server.shutdown()


if __name__ == "__main__":
    main()
