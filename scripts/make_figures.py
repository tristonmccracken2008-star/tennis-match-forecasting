"""Draw the README figures from the aggregate tables in results/. Run: python scripts/make_figures.py"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tennis_forecasting.costs import break_even_edge  # noqa: E402

BLUE, ORANGE, GREY = "#1f5a92", "#c96f2e", "#777777"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160,
                     "legend.frameon": False})


def rows(name):
    with open(ROOT / "results" / name, newline="") as f:
        return list(csv.DictReader(f))


def intervals(ax, y, r, colour, marker, label, mid="difference", lo="lo", hi="hi"):
    m = [float(x[mid]) for x in r]
    ax.errorbar(m, y, xerr=[[a - float(x[lo]) for a, x in zip(m, r)], [float(x[hi]) - a for a, x in zip(m, r)]],
                fmt=marker, color=colour, capsize=2.5, ms=5, lw=1.2, label=label)


def finish(fig, ax, name, names, xlabel, zero=True):
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color="#e6e6e6", lw=0.7)
    ax.set_axisbelow(True)
    if zero:
        ax.axvline(0, color=GREY, lw=0.9, ls="--")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(ROOT / "figures" / name)
    plt.close(fig)


def main():
    (ROOT / "figures").mkdir(exist_ok=True)

    r = rows("prematch_models.csv")
    fig, ax = plt.subplots(figsize=(6.6, 3.7))
    for key, c, m, lab in (("log_loss_jan_jun_2026", BLUE, "o", "Jan-Jun 2026"), ("log_loss_jul_oct_2026", ORANGE, "s", "Jul-15 Oct 2026")):
        ax.plot([float(x[key]) for x in r], range(len(r)), m, color=c, label=lab)
    finish(fig, ax, "prematch_models.png", [x["model"] for x in r], "Log loss (lower is better; axis does not start at zero)", zero=False)

    r = rows("qualifying_results_effect.csv")
    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    for k, c, m, off, lab in ((1, BLUE, "o", -0.15, "Apr 2025-Jun 2026"), (2, ORANGE, "s", 0.15, "Jul-19 Dec 2026")):
        intervals(ax, [i + off for i in range(len(r))], r, c, m, lab, f"change_{k}", f"lo_{k}", f"hi_{k}")
    finish(fig, ax, "qualifying_results_effect.png", [x["group"] for x in r], "Change in log loss (negative: added results help)")

    r = rows("model_vs_market.csv")
    names = [f"{x['benchmark'].replace(', all', '')}, {x['setting']}\n{x['period']} (n = {int(x['matches']):,})" for x in r]
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    for s, c, m in (("pre-match", BLUE, "o"), ("in-play", ORANGE, "s")):
        i = [k for k, x in enumerate(r) if x["setting"] == s]
        intervals(ax, i, [r[k] for k in i], c, m, s.capitalize())
    finish(fig, ax, "model_vs_market.png", names, "Model minus market log loss (positive: market more accurate)")

    r = rows("delayed_price_adjustment.csv")
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    for s, c, m in (("development", BLUE, "o"), ("holdout", ORANGE, "s")):
        i = [k for k, x in enumerate(r) if x["role"] == s]
        intervals(ax, i, [r[k] for k in i], c, m, s.capitalize(), "coefficient")
    finish(fig, ax, "delayed_price_adjustment.png", [x["sample"] for x in r], "Share of a five-minute price move not yet in the price")

    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    mids = [k / 100 for k in range(5, 96)]
    for s, c, ls in ((0.01, BLUE, "-"), (0.02, ORANGE, "--"), (0.04, GREY, "-.")):
        ax.plot([100 * m for m in mids], [100 * break_even_edge(m, s) for m in mids], color=c, ls=ls, label=f"{100 * s:.0f} cent spread")
    ax.set_xlabel("Contract midpoint (cents)")
    ax.set_ylabel("Required edge (cents)")
    ax.set_ylim(0)
    ax.grid(color="#e6e6e6", lw=0.7)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(ROOT / "figures" / "break_even_edge.png")


if __name__ == "__main__":
    main()
