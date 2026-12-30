#!/usr/bin/env python3
"""The independent check: what the runs say of their boxes, put to a SAT solver.

    python3 scripts/second_solver.py                         twenty boxes of a run of each instance
    python3 scripts/second_solver.py --every-box             every box of all the runs
    python3 -I scripts/second_solver.py --datasets FOLDER    and the points met on the way, to the library

It reads the runs of runs/ (scripts/run.py makes them) and shares no code with the program. A box is a
reason when CaDiCaL, a solver for propositional logic, asked through PySAT, finds in it no point of another
class. Of each instance it takes the longest run with the commitment child first, and of this run twenty
boxes with a certificate, drawn at random by the name of the instance, or all of them if they are fewer or
if the run ended within 1,000,000 nodes. With --every-box it takes every box of every run of the instance,
in the three orders.

1. A box called maximal is a reason. The solver says it, one class after the other, with the rule of ties
   of the paper. A run calls a box maximal if it has a certificate, or if the exact test says so.
2. A box called maximal is maximal: each of its extensions by one cell holds a point of another class. The
   class of a point is computed by walking the trees, by a function that does not know the solver. The
   points found are moved towards the sample as long as their class stays another one, and kept: one point
   serves many boxes of an instance.
3. The list of a run that ended is complete: every reason lies in a box of the list. This is asked of the
   runs that ended within 1,000,000 nodes.
4. With --every-box, a box called not maximal is not: it lies strictly in a box that the solver has
   confirmed to be a reason, or one of its extensions by one cell is confirmed.
5. With --datasets, the ensembles are trained again, and the trees of the library give every point found the
   class computed by walking the trees of the instance, on inputs of 32-bit numbers in its cells. FOLDER
   holds the CSV files, as for scripts/train_forests.py. They come from outside: start Python with -I then.

The leaves hold integers. Under the hard vote they are 0 and 1, and the row of a class is written as clauses.
Under the soft vote they are the fractions of the library times a power of two, of about seventy bits, and in
boosted trees its 32-bit numbers times a power of two: the row of a class is then kept beside the solver, with
exact integers, and no number is rounded (the class Row). In the largest ensembles a question may take the
solver hours: at the first question that is hard for it, by a count of its steps, the row leaves the solver,
and from then on a bound computed with exact integers proves that a box holds no point of the class (the class
Program); there no solver is believed.

One line for each instance goes to runs/independent.jsonl, in the form of record/independent.jsonl.gz, which
has those of the paper; what is there is not asked again, unless a longer run of the instance has come since.
The script needs PySAT, SciPy and NumPy, and for point 5 scikit-learn and XGBoost. It ends with an error if it
finds a fault.
"""
import argparse
import collections
import csv
import functools
import gzip
import itertools
import json
import multiprocessing
import os
import random
import sys
import time
from decimal import Decimal
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
from pysat.card import CardEnc, EncType
from pysat.engines import Propagator
from pysat.solvers import Solver
from scipy.optimize import linprog
from scipy.sparse import csr_array

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I leaves this folder out
import ensembles  # noqa: E402
import run  # noqa: E402
from check import Line  # noqa: E402

SOLVER = "cadical195"  # CaDiCaL 1.9.5, by its name in PySAT
UNITS = 100000  # the most variables for the advantages of a class
TOLD = 50000  # what the solver can tell the engine of a row for a question, before the row leaves it
WHOLE = 1_000_000  # the nodes within which the list of a run that ended is asked in full
SEED = 20261231  # of docs/PROTOCOL.md, for point 5


class Forest:
    """An instance by its definition: the class of a cell vector, by walking the trees."""

    def __init__(self, instance):
        self.m = [len(t) for t in instance["thresholds"]]  # the thresholds of each feature
        self.trees = instance["trees"]
        self.sample = list(instance["cells"])
        leaves = [node["v"] for tree in self.trees for node in tree if "v" in node]
        self.classes = len(leaves[0]) if leaves else 1
        self.cstar = self.vote(self.sample)

    def scores(self, cells):
        """The sum of the leaves reached, for each class: integers, added exactly."""
        score = [0] * self.classes
        for tree in self.trees:
            node = tree[0]
            while "v" not in node:  # a point goes left at the threshold q when its cell is below q
                node = tree[node["l"] if cells[node["f"]] < node["q"] else node["r"]]
            for c, v in enumerate(node["v"]):
                score[c] += v
        return score

    def vote(self, cells):
        """The least class with the greatest sum of the leaves reached: the class of an ensemble."""
        score = self.scores(cells)
        return score.index(max(score))

    def around(self, lo, hi):
        """Whether [lo, hi] is a box of cells that holds the sample."""
        return len(lo) == len(hi) == len(self.m) and all(
            0 <= l <= a <= h <= mf for l, a, h, mf in zip(lo, self.sample, hi, self.m))


class Reasons:
    """Whether a box is a reason: the integer programs of the paper (its appendix on the oracle), for a
    SAT solver.

    The variables: for each feature f and each j = 1, ..., m_f, "the cell of f is at least j", so that an
    assignment is a cell vector; and for each leaf, "the point reaches it". A leaf is reached exactly when
    the tests on its path hold. This stands for the rows of the programs that ask for one leaf in each tree
    and for no two leaves without a common point: the leaves that are true are those of one cell vector.

    The row of a class c: c beats the class c* of the sample when the advantages of c over c* in the leaves
    reached sum to at least 0 if c < c*, and to at least 1 if c > c*, the rule of ties. The advantages are
    integers. In each tree the least of them counts 0, and a leaf with t more counts t, by t variables "the
    leaf reached has at least 1, ..., t more than the least". The row is then a cardinality constraint on
    these variables, written as clauses. Under the hard vote a tree has at most two of them: it does not vote
    for c*, and it votes for c. With large integers, as under the soft vote, the units would be too many: the
    row is then kept by an engine beside the solver, with exact integers (the class Row), and from its first
    hard question on it is decided without the solver (the class Program).

    There is one solver for each class c other than c*; a box is given to it as assumptions.
    """

    def __init__(self, forest):
        self.forest = forest
        self.base = [0]
        for mf in forest.m:
            self.base.append(self.base[-1] + mf)
        top = self.base[-1]
        # the cell is at least j + 1 only if it is at least j
        clauses = [[-(self.base[f] + j + 1), self.base[f] + j]
                   for f, mf in enumerate(forest.m) for j in range(1, mf)]
        trees = []  # for each tree, its leaves: the variable and the integers of each
        for tree in forest.trees:
            leaves = []
            stack = [(0, [])]  # a node, and the literals of the tests on its path
            while stack:
                i, path = stack.pop()
                node = tree[i]
                if "v" in node:
                    top += 1
                    clauses += [[-top, lit] for lit in path] + [[top] + [-lit for lit in path]]
                    leaves.append((top, node["v"]))
                else:
                    test = self.base[node["f"]] + node["q"]  # true: the point goes right
                    stack += [(node["l"], path + [-test]), (node["r"], path + [test])]
            trees.append(leaves)
        self.solvers, self.engines = [], 0  # the rows kept by an engine are counted
        self.programs, self.rows = [], {}  # the rows decided by a bound, and those of the engines
        for c in range(forest.classes):
            if c == forest.cstar:
                continue
            need = 1 if c > forest.cstar else 0  # the rule of ties
            advantages = [[v[c] - v[forest.cstar] for _, v in leaves] for leaves in trees]
            if sum(max(advantage) - min(advantage) for advantage in advantages) > UNITS:
                solver, row = self.wide(clauses, trees, advantages, need, top)
                self.solvers += [solver] if solver else []
                if row:
                    self.rows[solver] = row, c, need
                    self.engines += 1
                continue
            units, rows, last = [], [], top
            for leaves, advantage in zip(trees, advantages):
                least = min(advantage)
                need -= least
                for t in range(1, max(advantage) - least + 1):
                    last += 1
                    units.append(last)
                    rows.append([-last] + [
                        y for (y, _), d in zip(leaves, advantage) if d - least >= t])
            if need > len(units):
                continue  # c beats c* nowhere
            if need > 0:
                row = CardEnc.atleast(units, need, top_id=last, encoding=EncType.totalizer)
                rows += row.clauses
            self.solvers.append(Solver(name=SOLVER, bootstrap_with=clauses + rows))

    def wide(self, clauses, trees, advantages, need, top):
        """The solver of a class whose advantages are large integers, or None if it beats nowhere,
        and the engine that keeps its row, or None if every point is one of the class.

        In each tree the distinct advantages of its leaves are its levels, the least one first.
        A variable for each level but the first says "the leaf reached has at least this
        advantage": it is true exactly when one of the leaves that have it is reached. The row
        itself, "the levels reached sum to what is needed", is not written: an engine keeps it.
        """
        rows, levels, variables = [], [], []
        for leaves, advantage in zip(trees, advantages):
            distinct = sorted(set(advantage))
            need -= distinct[0]
            above = []
            for level in distinct[1:]:
                top += 1
                reached = [y for (y, _), d in zip(leaves, advantage) if d >= level]
                rows += [[-top] + reached] + [[-y, top] for y in reached]
                above.append(top)
            rows += [[-b, a] for a, b in zip(above, above[1:])]
            rows.append([y for y, _ in leaves])  # a leaf of the tree is reached
            levels.append([level - distinct[0] for level in distinct])
            variables.append(above)
        if need > sum(tree[-1] for tree in levels):
            return None, None  # c beats c* nowhere
        solver = Solver(name=SOLVER, bootstrap_with=clauses + rows)
        if need <= 0:
            return solver, None
        if SOLVER != "cadical195":
            raise ValueError("a row of large integers needs the engine of CaDiCaL 1.9.5")
        row = Row(levels, variables, need)
        solver.connect_propagator(row)
        for variable in itertools.chain(*variables):
            solver.observe(variable)
        return solver, row

    def counterexample(self, lo, hi):
        """A cell vector of the box with a class other than c*, or None: the box is a reason."""
        m, base = self.forest.m, self.base
        box = [base[f] + lo[f] for f in range(len(m)) if lo[f] > 0]
        box += [-(base[f] + hi[f] + 1) for f in range(len(m)) if hi[f] < m[f]]
        for solver in list(self.solvers):
            model = solver.get_model() if solver.solve(assumptions=box) else None
            self.leave(solver)
            if model is not None:
                return self.trusted(lo, hi, [sum(model[i] > 0 for i in range(base[f], base[f + 1]))
                                             for f in range(len(m))])
        for program in self.programs:
            cells = program.point(lo, hi)
            if cells is not None:
                return self.trusted(lo, hi, cells)
        return None

    def leave(self, solver):
        """A row whose last question was too hard for the solver goes over to the bound, which decides
        that question too: the engine has stopped the solver, and its answer is not one."""
        row, c, need = self.rows.get(solver, (None, 0, 0))
        if row and row.over():
            del self.rows[solver]
            self.solvers.remove(solver)
            solver.delete()
            self.programs.append(Program(self.forest, c, need))
        elif row:
            row.start = row.told

    def trusted(self, lo, hi, cells):
        """A solution is not trusted: its point is in the box, and the trees say its class. Then the
        point takes the cells of the sample, one feature after the other, where its class stays
        another one: so it lies in more boxes around the sample, and spares more questions."""
        forest = self.forest
        inside = all(l <= k <= h for l, k, h in zip(lo, cells, hi))
        if not inside or forest.vote(cells) == forest.cstar:
            raise RuntimeError("the solver returned a point that is not a counterexample")
        for f, k in enumerate(forest.sample):
            if cells[f] != k:
                moved = cells[:f] + [k] + cells[f + 1:]
                if forest.vote(moved) != forest.cstar:
                    cells = moved
        return cells


class Row(Propagator):
    """The row of a class with large integers, kept beside the solver: no number is rounded.

    The solver tells the engine which level variables it has made true or false. A tree whose
    variable of a level is false cannot be at that level or above: the highest level left to
    each tree, summed over the trees with exact integers, is the most that the class can still
    gain. When it is less than what the row needs, the engine gives the solver the clause "some
    tree is above the level left to it". The clause follows from the row for any such levels,
    whatever the solver has done: so an answer "no point" loses no counterexample. A solution
    is accepted only if its levels sum to what is needed; and, as for every solution, its point
    is then walked through the trees. The engine also says what to try next: the tree that has the most
    to give takes the highest level left to it. This orders the search, and no answer rests on it.
    When the solver has told it too much for one question the engine stops it, and the row leaves it.
    The interface is IPASIR-UP, of CaDiCaL 1.9.5.
    """

    def __init__(self, levels, variables, need):
        super().__init__()
        self.levels = levels  # for each tree: its advantages above the least one, increasing
        self.variables = variables  # for each tree: the variable of each level but the first
        self.need = need
        self.place = {v: (i, j) for i, tree in enumerate(variables) for j, v in enumerate(tree)}
        self.value, self.fixed = {}, set()  # what the solver has said, and what it will not undo
        self.trail, self.marks = [], []  # the variables in the order told; a mark for each level
        self.left = [len(tree) for tree in variables]  # the highest level left to each tree
        self.most = sum(tree[-1] for tree in levels)  # and what these levels sum to
        self.told = self.given = 0
        self.start = 0  # what it had been told before the question

    def on_assignment(self, lit, fixed=False):
        variable = abs(lit)
        self.told += 1
        if fixed:
            self.fixed.add(variable)
        if variable in self.value:
            if self.value[variable] != (lit > 0):
                raise RuntimeError("the solver gave a variable two values")
            return
        self.value[variable] = lit > 0
        self.trail.append(variable)
        i, j = self.place[variable]
        if lit < 0 and j < self.left[i]:  # the level j + 1 and those above it are lost
            self.most -= self.levels[i][self.left[i]] - self.levels[i][j]
            self.left[i] = j

    def on_new_level(self):
        self.told += 1
        self.marks.append(len(self.trail))

    def on_backtrack(self, to):
        self.told += 1
        if len(self.marks) <= to:
            return
        undone = self.trail[self.marks[to]:]
        del self.trail[self.marks[to]:], self.marks[to:]
        for variable in undone:
            if variable in self.fixed:
                self.trail.append(variable)
            else:
                del self.value[variable]
        for i in {self.place[variable][0] for variable in undone}:
            # the highest level of the tree whose variable is not false
            false = [j for j, v in enumerate(self.variables[i]) if self.value.get(v) is False]
            left = false[0] if false else len(self.variables[i])
            self.most += self.levels[i][left] - self.levels[i][self.left[i]]
            self.left[i] = left

    def over(self):
        """Whether the question is too hard for the solver."""
        return self.told - self.start > TOLD

    def check_model(self, model):
        return self.most >= self.need

    def has_clause(self):
        return self.most < self.need or self.over()

    def add_clause(self):
        if self.over():
            return []  # the empty clause, which stops the solver
        # Asked twice with nothing told in between: the solver did not find the clause false.
        if self.given == self.told:
            raise RuntimeError("the engine of a row and the solver disagree")
        self.given = self.told
        if sum(tree[left] for tree, left in zip(self.levels, self.left)) >= self.need:
            raise RuntimeError("the engine of a row has lost its count")
        return [tree[left] for tree, left in zip(self.variables, self.left) if left < len(tree)]

    def decide(self):
        most, chosen = 0, 0  # 0: the solver chooses
        for tree, variables, left in zip(self.levels, self.variables, self.left):
            if tree[left] > most and variables[left - 1] not in self.value:
                most, chosen = tree[left], variables[left - 1]
        return chosen

    def propagate(self):
        return []

    def provide_reason(self, lit):
        raise RuntimeError("the engine of a row propagates nothing")


class Program:
    """The row of a class that is too hard for the solver: decided by a bound, in exact integers.

    A test of a tree has two rows: the leaf reached is on its left only if the cell is below the
    threshold, on its right only if it is not. Give each row a number that is not negative. Then the
    advantages of the leaves reached at any point of a box sum to at most: the numbers of the rows on
    the left; plus, for each tree, the most among its leaves in the box of the advantage less the
    numbers of the rows that hold the leaf; plus, for each feature, the most among its cells in the
    box of the sum, over the thresholds up to the cell, of the numbers of the rows on the right less
    those on the left. Each row adds to the sum something that is not negative, and the rest is the
    most of each part apart. When this is less than what the row of the class needs, the box holds no point
    of the class. It is computed with the integers of Python, and it holds for any numbers.

    The numbers come from a linear program, the relaxation of the integer program of the class, solved
    in floating point by `linprog` of SciPy: they are the values of its dual, rounded. No
    answer rests on them: worse numbers give a larger bound. Where the bound does not decide, the
    point that the program suggests is walked through the trees; if it is not of another class, the
    box is cut in two at a threshold on which the program is in doubt, and each half is asked.
    """

    def __init__(self, forest, c, need):
        self.forest, self.need, self.solved = forest, need, 0
        tests, held, values, self.first, self.tree = [], [], [], [], []
        for tree in forest.trees:
            advantages = [n["v"][c] - n["v"][forest.cstar] for n in tree if "v" in n]
            if min(advantages) == max(advantages):  # the tree does not tell c from c*
                self.need -= advantages[0]
                continue
            self.first.append(len(values))
            stack = [(0, [])]  # a node, and the rows that hold the leaves below it
            while stack:
                at, rows = stack.pop()
                node = tree[at]
                if "v" in node:
                    held += [(row, len(values)) for row in rows]
                    values.append(node["v"][c] - node["v"][forest.cstar])
                    self.tree.append(len(self.first) - 1)
                else:  # the rows 2 n and 2 n + 1: the left and the right of the test n
                    stack += [(node["l"], rows + [2 * len(tests)]),
                              (node["r"], rows + [2 * len(tests) + 1])]
                    tests.append((node["f"], node["q"]))
        self.tree, self.value = np.array(self.tree), np.array(values, object)
        self.scale = float(max(abs(value) for value in values))
        self.f, self.q = np.array(tests).T
        self.row, self.leaf = np.array(held).T
        # the thresholds, one after the other: the feature of each, and its number
        self.of = np.repeat(np.arange(len(forest.m)), forest.m)
        self.at = np.concatenate([np.arange(1, mf + 1) for mf in forest.m])
        self.place = np.concatenate([[0], np.cumsum(forest.m)])[self.f] + self.q - 1

    def point(self, lo, hi):
        """A point of another class in the box, or None: the class c beats c* at no point of it."""
        boxes = [(np.array(lo), np.array(hi))]
        while boxes:
            lo, hi = boxes.pop()
            inside = np.flatnonzero((lo[self.of] < self.at) & (hi[self.of] >= self.at))
            if not len(inside):  # one cell vector
                if self.forest.vote(lo.tolist()) != self.forest.cstar:
                    return lo.tolist()
                continue
            part = self.part(lo, hi, inside)
            if self.excludes(part, np.zeros(len(part.right), object)):
                continue
            numbers, up = self.solve(part)
            if self.excludes(part, numbers):
                continue
            cells = lo + np.bincount(part.of[up > 0.5], minlength=len(lo))
            if self.forest.vote(cells.tolist()) != self.forest.cstar:
                return cells.tolist()
            # the threshold most in doubt, by the numbers of its rows
            weight = np.full(len(part.of), 1e-6)
            np.add.at(weight, part.threshold, (numbers / self.scale).astype(float))
            cut = (np.minimum(up, 1 - up) * weight).argmax()
            f, q = part.of[cut], self.at[inside[cut]]
            below, above = hi.copy(), lo.copy()
            below[f], above[f] = q - 1, q
            halves = [(lo, below), (above, hi)]  # the likelier half is asked first
            boxes += halves if up[cut] > 0.5 else halves[::-1]
        return None

    def part(self, lo, hi, inside):
        """The part of the row that a box leaves open, with the thresholds inside the box."""
        reached = np.stack([lo[self.f] < self.q, hi[self.f] >= self.q], 1)  # the sides of each test
        alive = np.ones(len(self.value), bool)
        alive[self.leaf[~reached.ravel()[self.row]]] = False
        leaves = np.flatnonzero(alive)
        # the rows of the tests that the box leaves open, on the leaves that it reaches
        kept = np.repeat(reached.all(1), 2)[self.row] & alive[self.leaf]
        rows, row = np.unique(self.row[kept], return_inverse=True)
        of = self.of[inside]
        return SimpleNamespace(
            value=self.value[leaves], tree=self.tree[leaves], row=row,
            leaf=np.searchsorted(leaves, self.leaf[kept]), right=rows % 2 == 1,
            threshold=np.searchsorted(inside, self.place[rows // 2]), of=of,
            trees=np.searchsorted(leaves, self.first),  # the first leaf of each tree
            features=np.flatnonzero(np.append(True, of[1:] != of[:-1])))  # and the first threshold

    def excludes(self, part, numbers):
        """Whether the bound, with these numbers for the rows, is less than what is needed: exact."""
        value = part.value.copy()
        np.subtract.at(value, part.leaf, numbers[part.row])
        gain = np.zeros(len(part.of), object)
        np.add.at(gain, part.threshold, np.where(part.right, numbers, -numbers))
        most = numbers[~part.right].sum() + np.maximum.reduceat(value, part.trees).sum()
        for own in np.split(gain, part.features[1:]):  # the cells of a feature, the lowest one first
            most += max(0, np.cumsum(own).max())
        return most < self.need

    def solve(self, part):
        """The linear program in a box: the numbers of the rows, and for each threshold inside the
        box how much it says that the cell is at least that threshold, from 0 to 1."""
        self.solved += 1
        leaves, rows, inside = len(part.value), len(part.right), len(part.of)
        pairs = np.flatnonzero(part.of[1:] == part.of[:-1])  # at least q + 1 only if at least q
        line, one = rows + np.arange(len(pairs)), np.ones(len(pairs))
        i, j, x = (np.concatenate(entries) for entries in zip(
            (part.row, part.leaf, np.ones(len(part.row))),
            (np.arange(rows), leaves + part.threshold, np.where(part.right, -1.0, 1.0)),
            (line, leaves + pairs + 1, one), (line, leaves + pairs, -one)))
        got = linprog(
            np.concatenate([-(part.value / self.scale).astype(float), np.zeros(inside)]),
            A_ub=csr_array((x, (i, j)), (rows + len(pairs), leaves + inside)),
            b_ub=np.concatenate([np.where(part.right, 0.0, 1.0), np.zeros(len(pairs))]),
            A_eq=csr_array((np.ones(leaves), (part.tree, np.arange(leaves))),
                           (len(part.trees), leaves + inside)),
            b_eq=np.ones(len(part.trees)), bounds=(0, 1), method="highs-ds")
        if got.status != 0:  # nothing is known: the box is cut in two
            return np.zeros(rows, object), np.full(inside, 0.5)
        dual = np.maximum(-got.ineqlin.marginals[:rows], 0) * self.scale
        return np.array([int(number) for number in dual], object), got.x[leaves:]


class Rows:
    """Boxes, kept by columns: for each cell of each feature, one bit for each box that holds it. A
    point is a box of one cell vector. A question about all of them is asked to whole words of bits."""

    def __init__(self, m):
        self.of = np.repeat(np.arange(len(m)), np.array(m) + 1)  # the feature of each cell
        self.first = np.searchsorted(self.of, np.arange(len(m)))
        self.cell = np.arange(len(self.of)) - self.first[self.of]
        self.bits, self.n = np.zeros((len(self.of), 4), np.uint64), 0

    def add(self, lo, hi):
        word, bit = divmod(self.n, 64)
        if word == self.bits.shape[1]:
            self.bits = np.concatenate([self.bits, np.zeros_like(self.bits)], 1)
        self.bits[self.held(lo, hi), word] |= np.uint64(1 << bit)
        self.n += 1

    def held(self, lo, hi):
        """The cells that a box holds."""
        return (self.cell >= np.array(lo)[self.of]) & (self.cell <= np.array(hi)[self.of])

    def of_cells(self, cells):
        """The bits of some cells, one line for each."""
        return self.bits[cells, :(self.n + 63) // 64]


class Known:
    """What is known of an instance: points of another class, and boxes confirmed to be reasons.

    The boxes come from the solver, and the points are walked through the trees. No such point
    may lie in such a box: every new point is compared with the boxes, every new box with the
    points, and the script stops if the two disagree.
    """

    def __init__(self, m):
        self.m, self.list = np.array(m), []  # the points, one after the other
        self.points, self.boxes = Rows(m), Rows(m)

    def point(self, cells):
        if self.inside(cells, cells, strictly=False):
            raise RuntimeError("a point of another class in a box that the solver has confirmed")
        self.points.add(cells, cells)
        self.list.append(cells)

    def reason(self, lo, hi):
        """A box that the solver confirms; returns what `held` says of its extensions."""
        inside, held = self.held(lo, hi)
        if inside:
            raise RuntimeError("a known point of another class in a box that the solver confirms")
        self.boxes.add(lo, hi)
        return held

    def beside(self, lo, hi):
        """The features on which a box can be extended up, and down, with the cell that it gains."""
        up, down = np.flatnonzero(np.array(hi) < self.m), np.flatnonzero(np.array(lo))
        first = self.points.first
        return up, first[up] + np.array(hi)[up] + 1, down, first[down] + np.array(lo)[down] - 1

    def inside(self, lo, hi, strictly=True):
        """Whether the box lies in a confirmed box, other than itself if strictly."""
        first = self.boxes.first  # a confirmed box holds the two ends of the box on each feature
        within = np.bitwise_and.reduce(self.boxes.of_cells(np.append(first + lo, first + hi)))
        if strictly:  # and one more cell
            _, above, _, below = self.beside(lo, hi)
            within &= np.bitwise_or.reduce(self.boxes.of_cells(np.append(above, below)))
        return bool(within.any())

    def held(self, lo, hi):
        """Whether a known point is in the box, and which extensions by one cell hold one."""
        outside = np.flatnonzero(~self.points.held(lo, hi))
        if not len(outside):
            return self.points.n > 0, {"+": set(), "-": set()}
        starts = np.flatnonzero(np.diff(self.points.of[outside], prepend=-1))
        out = np.bitwise_or.reduceat(self.points.of_cells(outside), starts)  # a line for a feature
        so_far = np.bitwise_or.accumulate(out)
        twice = np.bitwise_or.reduce(so_far[:-1] & out[1:])
        once = so_far[-1] & ~twice  # the points outside the box on one feature only
        up, above, down, below = self.beside(lo, hi)
        return sum(map(int.bit_count, so_far[-1].tolist())) < self.points.n, {
            "+": set(up[(self.points.of_cells(above) & once).any(1)].tolist()),
            "-": set(down[(self.points.of_cells(below) & once).any(1)].tolist())}


def extensions(lo, hi, m):
    """The extensions of a box by one cell: the feature, the side, the box."""
    for f in range(len(m)):
        if hi[f] < m[f]:
            yield f, "+", lo, hi[:f] + [hi[f] + 1] + hi[f + 1:]
        if lo[f] > 0:
            yield f, "-", lo[:f] + [lo[f] - 1] + lo[f + 1:], hi


def missing(forest, reasons, boxes, known):
    """Point 3: None if every reason lies in a box of the list, or a reason that lies in none.

    A box around the sample is the set of the cells that it holds besides those of the sample:
    one variable for each of them. The solver is asked for a box J that lies in no box of the
    list and holds no known point of another class. If there is none, every box around the
    sample lies in a box of the list or is not a reason: the list is complete. If there is one,
    the trees are asked the class of its far corner, a point of J (the lemma of the paper on critical boxes). A far
    corner of another class is one more known point. Otherwise J is shrunk until it is critical
    for the list, and by the lemma it is then a reason exactly when its far corner has the class
    of the sample. The lemma asks that the boxes of the list be reasons: point 1 has said so.
    """
    a, m = forest.sample, forest.m
    features = range(len(m))
    var = {}
    for f in features:
        for k in range(m[f] + 1):
            if k != a[f]:
                var[f, k] = len(var) + 1
    solver = Solver(name=SOLVER)
    for (f, k), v in var.items():  # the cells of a feature are an interval
        if abs(k - a[f]) > 1:
            solver.add_clause([-v, var[f, k - 1 if k > a[f] else k + 1]])
    for lo, hi in boxes:  # J holds a cell just outside the box
        solver.add_clause([var[f, hi[f] + 1] for f in features if hi[f] < m[f]]
                          + [var[f, lo[f] - 1] for f in features if lo[f] > 0])

    def exclude(point):  # J does not hold the point
        solver.add_clause([-var[f, k] for f, k in enumerate(point) if k != a[f]])

    for point in known.list:
        exclude(point)
    solver.set_phases([-v for v in var.values()])  # small boxes first
    low = np.array([lo for lo, hi in boxes]).reshape(-1, len(m))
    high = np.array([hi for lo, hi in boxes]).reshape(-1, len(m))

    def in_no_box(lo, hi):
        return not ((low <= lo) & (high >= hi)).all(1).any()

    found = None
    while found is None and solver.solve():
        true = set(solver.get_model() or [])
        lo = [a[f] - sum(var[f, k] in true for k in range(a[f])) for f in features]
        hi = [a[f] + sum(var[f, k] in true for k in range(a[f] + 1, m[f] + 1)) for f in features]
        far = [l + h - k for l, h, k in zip(lo, hi, a)]
        if forest.vote(far) == forest.cstar:
            for f in features:  # shrink J, one cell at a time, while it lies in no box
                while hi[f] > a[f] and in_no_box(lo, hi[:f] + [hi[f] - 1] + hi[f + 1:]):
                    hi[f] -= 1
                while lo[f] < a[f] and in_no_box(lo[:f] + [lo[f] + 1] + lo[f + 1:], hi):
                    lo[f] += 1
            far = [l + h - k for l, h, k in zip(lo, hi, a)]
            if forest.vote(far) == forest.cstar:
                if reasons.counterexample(lo, hi) is not None:
                    raise RuntimeError("the lemma and the solver disagree on a critical box")
                found = lo, hi
                continue
        known.point(far)
        exclude(far)
    solver.delete()
    return found


def check(instance, maximal, refused, lists):
    """Points 1 to 4 on one instance: the boxes that its runs call maximal, those that they call not
    maximal, and the lists of the runs that ended, by the places of their boxes in `maximal`. Returns the
    counts, the faults, the class of the sample, the points of another class met on the way, and their
    classes."""
    forest = Forest(instance)
    reasons = Reasons(forest)
    m = forest.m
    known = Known(m)
    count = {"asked": len(maximal), "reasons": 0, "extensions": 0, "refuted": 0, "lists": len(lists),
             "complete": 0, "refused": len(refused), "inside": 0, "extended": 0}
    faults = []

    def fault(point, lo, hi, what):
        box = [[l, h] for l, h in zip(lo, hi)]
        faults.append({"point": point, "box": box, "what": what})

    is_reason = []
    for lo, hi in maximal:
        # 1. no point of the box has another class
        found = reasons.counterexample(lo, hi) if forest.around(lo, hi) else "none"
        is_reason.append(found is None)
        if found is not None:
            fault(1, lo, hi, "not a box around the sample" if found == "none" else (
                "the cell vector %s has another class" % found))
            continue
        count["reasons"] += 1
        held = known.reason(lo, hi)
        # 2. each extension by one cell holds a point of another class
        for f, side, elo, ehi in extensions(lo, hi, m):
            count["extensions"] += 1
            if f not in held[side]:
                found = reasons.counterexample(elo, ehi)
                if found is None:
                    fault(2, lo, hi, "the extension on feature %d, side %s, is a reason" % (
                        f, side))
                    continue
                known.point(found)
            count["refuted"] += 1

    # 3. the list of a run that ended is complete
    for members in lists:
        if all(is_reason[i] for i in members):
            found = missing(forest, reasons, [maximal[i] for i in members], known)
            if found is None:
                count["complete"] += 1
            else:
                fault(3, *found, "a reason that lies in no box of the list")

    # 4. a box called not maximal is not, the widest first
    for lo, hi in sorted(refused, key=lambda box: (sum(box[0]) - sum(box[1]), box)):
        if not forest.around(lo, hi):
            fault(4, lo, hi, "not a box around the sample")
            continue
        if known.inside(lo, hi):
            count["inside"] += 1
            continue
        inside, held = known.held(lo, hi)
        for f, side, elo, ehi in extensions(lo, hi, m):
            if inside or f in held[side]:  # the extension holds a point of another class
                continue
            found = reasons.counterexample(elo, ehi)
            if found is None:
                known.reason(elo, ehi)
                count["extended"] += 1
                break
            known.point(found)
        else:
            fault(4, lo, hi, "in no confirmed reason, and no extension by one cell is a reason")

    for solver in reasons.solvers:
        solver.delete()
    count["bounded"] = len(reasons.programs)
    count["points"] = len(known.list)
    points = np.array(known.list, np.int16).reshape(-1, len(m))
    return count, faults, forest.cstar, points, [forest.vote(point) for point in known.list]


# ---- point 5: the libraries

@functools.lru_cache(maxsize=1)
def training_part(folder, dataset):
    """The training part of a dataset, as docs/PROTOCOL.md defines it."""
    from sklearn.model_selection import train_test_split
    with open(os.path.join(folder, dataset, dataset + ".csv"), newline="") as f:
        rows = [row for row in csv.reader(f) if row][1:]
    labels = [row[-1].strip() for row in rows]
    try:  # the classes in increasing order, as numbers if all of them are numbers
        order = sorted(set(labels), key=float)
    except ValueError:
        order = sorted(set(labels))
    kept = [label for label in order if labels.count(label) >= 5]
    x = np.array([[float(v) for v in row[:-1]] for row, label in zip(rows, labels) if label in kept])
    y = np.array([kept.index(label) for label in labels if label in kept])
    x_train, _, y_train, _ = train_test_split(x, y, test_size=0.3, random_state=SEED, stratify=y)
    return x_train, y_train


def forest_of(model, line, x_train, y_train):
    """A forest of scikit-learn, trained as docs/PROTOCOL.md says. Returns the class that it gives to some
    inputs; its tests, as pairs of a feature and the largest 32-bit number that goes left; and, under the
    soft vote, the power of two by which its leaves are multiplied in the instances, after comparing every
    leaf, and a bound on how much the exact sums of two classes differ where the library gives another class
    than theirs.

    Under the hard vote the class of the library is the hard vote of its trees, the first class in a tie.
    Under the soft vote it is that of `predict`: the library adds the fractions of the leaves reached in
    floating point, in the order of the trees, divides by their number and takes the first of the greatest.
    What it can lose for n trees is n - 1 additions for each of the two classes, each rounded by at most
    2^-53 of a sum that is at most n, and two divisions: less than n^2 / 2^51."""
    from sklearn.ensemble import RandomForestClassifier
    size = line["size"]
    forest = RandomForestClassifier(n_estimators=size, max_depth=line["depth"], random_state=SEED)
    forest.fit(x_train, y_train)
    tests = []
    for tree in forest.estimators_:
        inner = tree.tree_.children_left != tree.tree_.children_right
        threshold = tree.tree_.threshold[inner]
        below = threshold.astype(np.float32)
        below = np.where(below > threshold, np.nextafter(below, np.float32(-np.inf)), below)
        tests += zip(tree.tree_.feature[inner], below)
    if line["kind"] == "soft":
        scale = exponent(forest, model["trees"], line["ensemble"])
        return lambda inputs: forest.predict(inputs).astype(int), tests, scale, Fraction(size ** 2, 2 ** 51)

    def hard_vote(inputs):
        votes = np.zeros((len(inputs), forest.n_classes_), int)
        for tree in forest.estimators_:
            votes[np.arange(len(inputs)), tree.predict(inputs).astype(int)] += 1
        return votes.argmax(1)  # the first of the greatest

    return hard_vote, tests, 0, Fraction(0)


def exponent(forest, trees, name):
    """Under the soft vote the integers of the leaves are the fractions that the library keeps in its
    leaves, each a 64-bit number, times one power of two, the same for all the leaves of the forest. Returns
    its exponent, after comparing every leaf."""
    kept = {}
    for t, (tree, nodes) in enumerate(zip(forest.estimators_, trees)):
        if len(nodes) != tree.tree_.node_count:
            raise ValueError(name + ": the forest trained here has not the trees of the instances")
        for at, node in enumerate(nodes):
            if "v" in node:  # a fraction as a whole number over a power of two
                kept[t, at] = [float(x).as_integer_ratio() for x in tree.tree_.value[at][0]]
    # the exponent, from a fraction that is not zero
    scale = max((d.bit_length() - 1) + (trees[t][at]["v"][c] // n).bit_length() - 1
                for (t, at), fractions in kept.items() for c, (n, d) in enumerate(fractions) if n)
    for (t, at), fractions in kept.items():
        if trees[t][at]["v"] != [n << scale - (d.bit_length() - 1) for n, d in fractions]:
            raise ValueError(name + ": the forest trained here has not the leaves of the instances")
    return scale


def boosted_trees_of(model, line, x_train, y_train):
    """The same for an ensemble of XGBoost, whose class is that of `predict`.

    With two classes a round adds one tree, of the second class; otherwise one tree for each class. The last
    tree of an instance has the numbers at the start. For n rounds, with B the largest sum of absolute values
    of a class, a score of n additions in 32 bits is less than n B / 2^23 away from the exact one; and
    `predict`, which makes probabilities of the scores, takes no class whose score is 2^-21 or more below the
    greatest one."""
    import xgboost
    name, trees_here = line["ensemble"], model["trees"]
    classes = len(trees_here[-1][0]["v"])
    ensemble = xgboost.XGBClassifier(n_estimators=line["size"], max_depth=line["depth"], random_state=SEED, n_jobs=1)
    ensemble.fit(x_train, y_train)
    kept = json.loads(ensemble.get_booster().save_raw("json").decode())
    trees = kept["learner"]["gradient_booster"]["model"]["trees"]
    if len(trees) != len(trees_here) - 1:
        raise ValueError(name + ": the ensemble trained here has not the trees of the instances")
    tests, scales, most = [], set(), [0] * classes
    for at, (tree, nodes) in enumerate(zip(trees, trees_here)):
        c = 1 if classes == 2 else at % classes
        largest = 0
        for left, feature, number, node in zip(tree["left_children"], tree["split_indices"],
                                               tree["split_conditions"], nodes, strict=True):
            number = np.float32(number)
            if left != -1:  # the test is x < number, on 32-bit numbers
                tests.append((feature, np.nextafter(number, np.float32(-np.inf))))
                continue
            if any(v for k, v in enumerate(node["v"]) if k != c):
                raise ValueError(name + ": a leaf that counts for a class that is not of its tree")
            if number or node["v"][c]:
                scales.add(Fraction(node["v"][c]) / Fraction(float(number)))
            largest = max(largest, abs(node["v"][c]))
        most[c] += largest
    if len(scales) != 1 or not min(scales) in [2 ** k for k in range(200)]:
        raise ValueError(name + ": the ensemble trained here has not the leaves of the instances")
    scale = int(scales.pop())
    most = max(sums + abs(start) for sums, start in zip(most, trees_here[-1][0]["v"]))
    lost = Fraction(line["size"] * most, scale << 22) + Fraction(1, 2 ** 21)
    return lambda inputs: ensemble.predict(inputs).astype(int), tests, scale.bit_length() - 1, lost


def library(folder, ensemble, found):
    """The classes of the points found, asked to the ensemble of the library, trained here again. `found` has
    some instances of the ensemble, each with the class of its sample, its points and their classes.

    A cell vector becomes two inputs of 32-bit numbers, at the two ends of its cells: on each feature the
    least such number above the threshold below the cell, and the threshold above it; in the first cell and
    in the last one, which have one threshold, the numbers just below it and just above it. The sample of
    each instance, as it is written there, is asked too.

    The class of the instance is that of the exact sums, and the library adds in floating point, so the two
    may differ, but only where the exact sums of the two classes are closer than what the library can have
    lost. Such inputs are counted, with the largest difference; any other is a fault. Returns the counts and
    the faults of each instance."""
    line, model = ensembles.descriptions()[ensemble], found[0][0]
    if any(instance["trees"] != model["trees"] or instance["thresholds"] != model["thresholds"]
           for instance, _, _, _ in found):
        raise ValueError(ensemble + ": its instances have not the same trees")
    trained = boosted_trees_of if line["kind"] == "boosted" else forest_of
    class_of, tests, scale, lost = trained(model, line, *training_part(folder, line["dataset"]))
    # the ensemble trained here has the thresholds of the instances
    used = [set() for _ in model["thresholds"]]
    for f, value in tests:
        used[f].add(float(value))
    if [sorted(values) for values in used] != [[float(v) for v in t] for t in model["thresholds"]]:
        raise ValueError(ensemble + ": the ensemble trained here has not the thresholds of the instances")
    lower, upper = [], []
    for thresholds in model["thresholds"]:
        t = np.array([float(v) for v in thresholds], np.float32)
        above = np.nextafter(t, np.float32(np.inf))
        lower.append(np.concatenate([np.nextafter(t[:1], np.float32(-np.inf)), above]))
        upper.append(np.concatenate([t, above[-1:]]))
        if not len(t):  # a feature with no threshold has one cell
            lower[-1] = upper[-1] = np.zeros(1, np.float32)
    results = []
    for instance, cstar, points, classes in found:
        inputs = [np.array([[float(v) for v in instance["sample"]]], np.float32)]
        inputs += [np.stack([ends[f][points[:, f]] for f in range(points.shape[1])], axis=1)
                   for ends in (lower, upper)]
        inputs = np.concatenate(inputs)
        cells = [instance["cells"]] + 2 * points.tolist()
        expected = np.array([cstar] + 2 * classes)
        got = class_of(inputs)
        faults, close, largest = [], 0, Fraction(0)
        for at in np.flatnonzero(got != expected):  # the exact sums of the two classes, a tree counting 1
            score = Forest(instance).scores(cells[at])
            apart = Fraction(score[expected[at]] - score[got[at]], 2 ** scale)
            if apart < lost:
                close, largest = close + 1, max(largest, apart)
            else:
                faults.append({"point": 5, "cells": cells[at], "what": "the library gives the class %d, the "
                               "trees of the instance %d" % (got[at], expected[at])})
        results.append(({"inputs": len(inputs), "same": int((got == expected).sum()), "close": close,
                         "apart": "%.2E" % (Decimal(largest.numerator) / Decimal(largest.denominator))}, faults))
    return results


# ---- the runs

def line_of(row):
    with gzip.open(run.place(row)) as f:
        return Line(f.read())


def some_boxes(rows, name, boxes):
    """The boxes with a certificate of the longest run, or some of them; and its list, if it is asked."""
    row = max(rows, key=lambda row: row["nodes"])
    line = line_of(row)
    chosen = [i for i, (_, _, certified, _) in enumerate(line.nodes) if certified is not None]
    whole = row["ended"] and row["nodes"] <= WHOLE
    if not whole and len(chosen) > boxes:
        chosen = random.Random(name).sample(chosen, boxes)
    maximal = [(line.low[i].tolist(), line.high[i].tolist()) for i in chosen]
    return maximal, [], [list(range(len(maximal)))] if whole else []


def every_box(rows):
    """The boxes that the runs of an instance call maximal, those that they call not maximal, and the lists of
    the runs that ended: a box, and a list, once each."""
    maximal, refused, lists = {}, {}, []
    for row in rows:
        line, members = line_of(row), []
        for low, high, (_, _, certified, exact) in zip(line.low.tolist(), line.high.tolist(), line.nodes):
            box = tuple(low), tuple(high)
            if certified is not None or exact:
                members.append(maximal.setdefault(box, len(maximal)))
            else:
                refused[box] = True
        if row["ended"] and sorted(members) not in lists:
            lists.append(sorted(members))
    as_lists = lambda boxes: [(list(low), list(high)) for low, high in boxes]
    return as_lists(maximal), as_lists(refused), lists


def one(job):
    """The check of some instances of an ensemble, with their runs: one line for each."""
    ensemble, samples, args = job
    instances, lines, found = ensembles.instances(ensemble), [], []
    for sample, rows in samples:
        begun, instance = time.time(), json.loads(instances[sample - 1])
        asked = every_box(rows) if args.every_box else some_boxes(rows, instance["id"], args.boxes)
        count, faults, *of_points = check(instance, *asked)
        found.append((instance, *of_points))
        lines.append({"ensemble": ensemble, "sample": sample, "nodes": max(row["nodes"] for row in rows),
                      "ended": any(row["ended"] for row in rows), **count, "faults": faults,
                      "seconds": round(time.time() - begun, 1)})
    if args.datasets:
        for line, (count, faults) in zip(lines, library(args.datasets, ensemble, found)):
            line.update(count)
            line["faults"] += faults
    return lines


def main():
    parser = argparse.ArgumentParser(description="Put what the runs say of their boxes to a SAT solver.")
    parser.add_argument("only", nargs="*", metavar="NAME", help="some ensembles, or all those of some datasets")
    parser.add_argument("--boxes", type=int, default=20, help="how many boxes of a long run")
    parser.add_argument("--every-box", action="store_true", help="every box of every run")
    parser.add_argument("--budget", type=int, help="only the runs with this budget, or that ended within it")
    parser.add_argument("--datasets", metavar="FOLDER", help="the CSV files, for point 5")
    parser.add_argument("--processes", type=int, default=4)
    args = parser.parse_args()
    names = set(ensembles.chosen(args.only))
    runs = collections.defaultdict(list)
    for row in run.rows():
        if row["ensemble"] in names and (args.every_box or row["order"] == "commitment") and (
                args.budget is None or row["budget"] == args.budget or row["ended"] and row["nodes"] <= args.budget):
            runs[row["ensemble"], row["sample"]].append(row)
    if not runs:
        sys.exit("no such runs in runs/: they are made by scripts/run.py")

    path = os.path.join(run.RUNS, "independent-every-box.jsonl" if args.every_box else "independent.jsonl")
    have = {(line["ensemble"], line["sample"]): line for line in run.rows(path)}
    todo = collections.defaultdict(list)
    for (ensemble, sample), rows in runs.items():
        line = have.get((ensemble, sample))
        if (line is None or line["nodes"] < max(row["nodes"] for row in rows)
                or args.datasets and "inputs" not in line):
            # the library is asked once for all the instances of an ensemble
            todo[ensemble, None if args.datasets else sample].append((sample, rows))
    print(f"{len(runs)} instances, {sum(map(len, todo.values()))} to check", flush=True)
    jobs = [(ensemble, samples, args) for (ensemble, _), samples in todo.items()]
    with multiprocessing.get_context("spawn").Pool(args.processes) as pool, open(path, "a") as f:
        for lines in pool.imap_unordered(one, jobs):
            for line in lines:
                f.write(json.dumps(line, separators=(",", ":")) + "\n")
                have[line["ensemble"], line["sample"]] = line
                for fault in line["faults"]:
                    print("FAULT", line["ensemble"], line["sample"], json.dumps(fault))
            f.flush()

    total = collections.Counter()
    for instance in runs:
        total.update({key: value for key, value in have[instance].items() if type(value) is int})
        total["faults"] += len(have[instance]["faults"])
    say = lambda text, *keys: print("  " + text.format(*(f"{total[key]:,}" for key in keys)))
    print(f"{len(runs):,} instances:")
    say("{} boxes called maximal, {} confirmed to be reasons", "asked", "reasons")
    say("{} extensions of them by one cell, {} with a point of another class", "extensions", "refuted")
    say("{} lists of runs that ended, {} complete", "lists", "complete")
    if args.every_box:
        say("{} boxes called not maximal: {} in a confirmed reason, {} with an extension that is a reason",
            "refused", "inside", "extended")
    say("{} classes that left the solver for the bound; {} points of another class", "bounded", "points")
    if args.datasets:
        say("{} inputs of the library, {} with the class of the instance, {} within its rounding",
            "inputs", "same", "close")
    say("{} faults", "faults")
    sys.exit(bool(total["faults"]))


if __name__ == "__main__":
    main()
