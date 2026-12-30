"""Draw the two figures of the README. Run evaluate.py first."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluate import HEURISTICS, REFERENCE, TEST_SEED, WEEKS, policies
from supply_chain import make_scenario, simulate

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
    "axes.axisbelow": True,
})
RL = ("RL, cost expert", "RL, blend 25% stability", "RL, blend 50% stability",
      "RL, blend 75% stability", "RL, stability expert")


def tradeoff(results):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True)
    for ax, case, title in zip(axes, ("normal", "disruption"), ("No disruption", "One disruption")):
        r = results[case]
        x = [r[n]["cost"]["mean"] for n in RL]
        y = [r[n]["bullwhip"]["mean"] for n in RL]
        ax.plot(x, y, color=BLUE, lw=2, marker="o", ms=8, mec="white", mew=1.5, label="RL experts and blends")
        ax.annotate("cost expert", (x[0], y[0]), (8, 0), textcoords="offset points", color=INK, fontsize=9)
        ax.annotate("stability expert", (x[-1], y[-1]), (0, -16), textcoords="offset points",
                    ha="center", color=INK, fontsize=9)
        names = list(HEURISTICS)
        ax.plot([r[n]["cost"]["mean"] for n in names], [r[n]["bullwhip"]["mean"] for n in names],
                color=ORANGE, ls="", marker="s", ms=8, mec="white", mew=1.5, label="Heuristics")
        for name, text, offset, side in ((names[0], "MRP, local", (8, 3), "left"),
                                         (names[1], "MRP, shared", (8, -3), "left"),
                                         (names[2], "echelon", (0, 9), "center")):
            ax.annotate(text, (r[name]["cost"]["mean"], r[name]["bullwhip"]["mean"]), offset,
                        textcoords="offset points", ha=side, color=INK, fontsize=9)
        ax.axhline(1, color=MUTED, lw=1, ls=(0, (3, 3)))
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.set_xlabel("Weekly cost")
        ax.set_xlim(0, max(max(x), r["MRP, local demand"]["cost"]["mean"]) * 1.25)
        ax.set_ylim(0, None)
    axes[0].set_ylabel("Bullwhip (1 = orders vary like demand)")
    axes[0].legend(frameon=False, loc="center right", bbox_to_anchor=(1, 0.68), fontsize=9)
    fig.tight_layout()
    fig.savefig("results/tradeoff.png", dpi=160)


def one_run(settings, run=0):
    """First run of the disruption test set, first training seed. Not chosen for its looks."""
    scenario = make_scenario(500, WEEKS, TEST_SEED, 1.0)
    group = policies(settings)
    lines = ((REFERENCE, ORANGE), ("RL, blend 50% stability", BLUE))
    weeks = np.arange(WEEKS)
    fig, axes = plt.subplots(2, 1, figsize=(9.6, 5.0), sharex=True)
    axes[0].plot(weeks, scenario.demand[run], color=MUTED, lw=1.2, label="Customer demand")
    for name, colour in lines:
        h = simulate(group[name][0], scenario)
        axes[0].plot(weeks, h["orders"][run, :, -1], color=colour, lw=2, label=name)
        axes[1].plot(weeks, h["backlog"][run, :, 0], color=colour, lw=2, label=name)
    for ax in axes:
        ax.axvspan(scenario.start[run], scenario.end[run], color="#efefef", zorder=0, lw=0)
        ax.set_ylim(0, None)
        ax.set_xlim(0, WEEKS - 1)
    axes[0].set_title("Orders to the external source", loc="left", color=INK, fontsize=11)
    axes[1].set_title("Customer backlog", loc="left", color=INK, fontsize=11)
    axes[1].set_xlabel("Week (grey: disruption)")
    axes[0].legend(frameon=False, ncol=3, fontsize=9, loc="lower right", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig("results/one_run.png", dpi=160)


if __name__ == "__main__":
    data = json.load(open("results/results.json"))
    tradeoff(data["results"])
    one_run(data["heuristic_settings"])
