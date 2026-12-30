"""The two figures of the paper, drawn from the rows of the runs. scripts/paper.py calls this module."""
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from run import SCALE

for name in ("fontTools", "matplotlib.font_manager"):
    logging.getLogger(name).setLevel(logging.CRITICAL)
INK, QUIET, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
WIDE, HALF, LINE = "#d9eafd", "#a3cbf8", "#1b64be"  # one hue: the wide band, the middle half, the median
ORDERS = {"commitment": ("#257de0", "solid", "C"),
          "renunciation": ("#f47230", (0, (4, 2)), "R"),
          "drawn": ("#00b894", (0, (1, 1.5)), "D")}
# Nothing in a file says when it was made: the same runs give the same bytes, with the same fonts and the same
# hash seed of Python, which scripts/paper.py fixes.
NOTHING = {"CreationDate": None, "ModDate": None, "Producer": None, "Creator": None}
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 7.5,
    "pdf.fonttype": 42, "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "mathtext.fontset": "custom",
    "mathtext.rm": "Helvetica", "mathtext.default": "rm"})


def bare(ax):
    ax.grid(True, color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors=QUIET, length=0, pad=3)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def bands(ax, xs, rows):
    """The median of the rows, the middle half of them, and from the 10th to the 90th percentile."""
    low, quarter, middle, three, high = np.quantile(rows, (.1, .25, .5, .75, .9), axis=0)
    ax.fill_between(xs, low, high, color=WIDE, linewidth=0, zorder=2)
    ax.fill_between(xs, quarter, three, color=HALF, linewidth=0, zorder=2.1)
    ax.plot(xs, middle, color=LINE, linewidth=1.6, zorder=3, solid_capstyle="round")


def power(n):
    return "0" if n == 0 else "1" if n == 1 else "10" if n == 10 else f"$10^{{{round(np.log10(n))}}}$"


def anytime(path, kinds, budget, least):
    """Two rows, with one column for each kind of ensembles, given by its name and its runs. Above, the
    maximal reasons certified against the nodes decided. Below, for the runs that ended with at least
    `least` nodes, the part of them against the part of the nodes."""
    fig, axes = plt.subplots(2, len(kinds), figsize=(4.75, 3.35), sharey="row")
    scale = [n for n in SCALE if 10 <= n <= budget]
    at = [SCALE.index(n) for n in scale]
    top = 0
    for (above, below), (name, rows) in zip(axes.T, kinds):
        counts = np.array([r["certified_at"] for r in rows])[:, at]
        bands(above, scale, counts)
        top = max(top, np.quantile(counts[:, -1], .9))
        above.set_xscale("log")
        above.set_yscale("symlog", linthresh=1, linscale=0.5)
        above.set_xlim(10, budget)
        bare(above)
        ticks = [10 ** e for e in range(1, round(np.log10(budget)) + 1)]
        above.set_xticks(ticks)
        above.set_xticklabels([power(t) for t in ticks])
        above.xaxis.set_minor_locator(plt.NullLocator())
        above.set_title(name, color=INK, fontsize=7.5, pad=4)
        above.set_xlabel("nodes decided", color=QUIET, labelpad=2)
        ended = np.array([np.array(r["certified_by"]) / r["maximal"] * 100
                          for r in rows if r["ended"] and r["nodes"] >= least])
        bands(below, np.arange(101), ended)
        below.plot([0, 100], [0, 100], color=QUIET, linewidth=0.8, linestyle=(0, (3, 2)), zorder=2.5)
        below.set_xlim(0, 100)
        below.set_ylim(0, 100)
        bare(below)
        hundredths = ["0", "25", "50", "75", "100%"]
        below.set_xticks([0, 25, 50, 75, 100])
        below.set_xticklabels(hundredths)
        below.set_yticks([0, 25, 50, 75, 100])
        below.set_yticklabels(hundredths)
        below.set_xlabel("part of the nodes of the run", color=QUIET, labelpad=2)
    ticks = [0] + [10 ** e for e in range(int(np.log10(top)) + 2)]
    for above in axes[0]:
        above.set_ylim(0, top * 1.5)
        above.set_yticks([t for t in ticks if t <= top * 1.5])
        above.set_yticklabels([power(t) for t in ticks if t <= top * 1.5])
        above.yaxis.set_minor_locator(plt.NullLocator())
    axes[0][0].set_ylabel("maximal reasons\ncertified", color=INK)
    axes[1][0].set_ylabel("part of all the\nmaximal reasons", color=INK)
    keys = [Line2D([], [], color=LINE, linewidth=1.6), Patch(color=HALF, linewidth=0), Patch(color=WIDE, linewidth=0),
            Line2D([], [], color=QUIET, linewidth=0.8, linestyle=(0, (3, 2)))]
    fig.legend(keys, ["median", "middle half", "10th to 90th percentile", "steady pace"], loc="upper center", ncol=4,
               frameon=False, handlelength=1.6, columnspacing=1.4, handletextpad=0.5, labelcolor=INK,
               borderaxespad=0.1)
    fig.tight_layout(pad=0.4, w_pad=0.9, h_pad=0.9, rect=(0, 0, 1, 0.945))
    fig.savefig(path, metadata=NOTHING)
    plt.close(fig)


def apart(ends, least):
    """Where to write the letters of lines that end at these heights, in increasing order, with at least
    `least` between two of them."""
    groups = []
    for place, end in enumerate(ends):
        groups.append((end - place * least, 1))
        while len(groups) > 1 and groups[-2][0] * groups[-1][1] > groups[-1][0] * groups[-2][1]:
            total, count = groups.pop()
            groups[-1] = (groups[-1][0] + total, groups[-1][1] + count)
    levels = [total / count for total, count in groups for _ in range(count)]
    return [level + place * least for place, level in enumerate(levels)]


def orders(path, kinds, budget):
    """The three orders: a row for each kind of ensembles, given by its name and, for each order, its
    runs, with the means of the maximal reasons certified and of those found against the nodes decided."""
    fig, axes = plt.subplots(len(kinds), 2, figsize=(4.75, 0.45 + 1.4 * len(kinds)), sharex=True, sharey=True,
                             squeeze=False)
    at = [i for i, n in enumerate(SCALE) if n <= budget]
    xs = [0] + [SCALE[i] for i in at]
    means = [{(o, which): np.concatenate([[0], np.mean([np.array(r[which])[at] for r in runs[o]], axis=0)])
              for o in ORDERS for which in ("certified_at", "found_at")} for _, runs in kinds]
    top = max(m.max() for by in means for m in by.values()) * 1.06
    for place, (name, runs) in enumerate(kinds):
        for ax, which, title in zip(axes[place], ("certified_at", "found_at"),
                                    ("Maximal reasons certified", "Maximal reasons found")):
            ends = []
            for o, (colour, dashes, letter) in ORDERS.items():
                ys = means[place][o, which]
                ax.plot(xs, ys, color=colour, linestyle=dashes, linewidth=1.6, zorder=3, solid_capstyle="round",
                        dash_capstyle="round", clip_on=False)
                ends.append((ys[-1], letter))
            ends.sort()
            for height, (_, letter) in zip(apart([end for end, _ in ends], 0.1 * top), ends):
                ax.annotate(letter, xy=(budget, max(height, 0.02 * top)), xytext=(4, 0),
                            textcoords="offset points", color=INK, ha="left", va="center", annotation_clip=False)
            bare(ax)
            ax.set_xlim(0, budget)
            ax.set_ylim(0, top)
            if place == 0:
                ax.set_title(title, color=INK, fontsize=7.5, pad=4)
            if place == len(kinds) - 1:
                ax.set_xlabel("millions of nodes decided", color=QUIET)
            ax.set_xticks([budget * i // 4 for i in range(5)])
            ax.set_xticklabels([f"{i / 4:g}" for i in range(5)])
            ax.yaxis.set_major_locator(plt.MaxNLocator(5, steps=[1, 2, 5, 10]))
            ax.yaxis.set_major_formatter(lambda y, _: f"{y:,.0f}")
        axes[place][0].set_ylabel(f"mean over {len(runs['commitment']):,} instances", color=QUIET)
        axes[place][0].annotate(name, xy=(0, 0.5), xycoords="axes fraction", xytext=(-46, 0),
                                textcoords="offset points", color=INK, rotation=90, ha="center", va="center")
    keys = [Line2D([], [], color=c, linestyle=d, linewidth=1.6, dash_capstyle="round") for c, d, _ in ORDERS.values()]
    fig.legend(keys, [f"{o} ({v[2]})" for o, v in ORDERS.items()], loc="upper center", ncol=3, frameon=False,
               handlelength=2.0, columnspacing=1.4, handletextpad=0.5, labelcolor=INK, borderaxespad=0.1)
    fig.tight_layout(pad=0.4, w_pad=1.6, h_pad=1.0, rect=(0, 0, 1, 1 - 0.195 / fig.get_size_inches()[1]))
    fig.savefig(path, metadata=NOTHING)
    plt.close(fig)
