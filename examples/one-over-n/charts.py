"""Draws the article's two charts from the files replicate_1n.py writes.

python charts.py --results results
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#8a8a8a"
SOURCE = (
    "Data: Kenneth R. French Data Library, monthly, value-weighted. "
    "120-month window, monthly rebalance. Computed with pyalloq 0.1.30. Not investment advice."
)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.edgecolor": GRID,
        "xtick.color": MUTED,
        "ytick.color": INK,
    }
)


def gap_chart(results: Path) -> None:
    """Sharpe minus 1/N's, with 95% intervals, before and after the paper's data ends."""
    order = [
        "Risk parity",
        "HRP",
        "Min-variance, shrunk",
        "Mean-variance, shrunk",
        "Mean-variance, long-only",
        "Min-variance, long/short",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), sharex=True, sharey=True)
    for ax, period, title in zip(
        axes, ("paper", "after"), ("In the paper's era", "After the paper's data ends")
    ):
        t = pd.read_csv(results / f"table_49_{period}.csv", index_col=0)
        first = {"paper": "Aug 1979 to Nov 2004", "after": "Dec 2004 to Oct 2026"}[
            period
        ]
        for y, name in enumerate(reversed(order)):
            d = float(t["diff_vs_1n"].loc[name])
            se = float(t["diff_se"].loc[name])
            ax.plot(
                [d - 1.96 * se, d + 1.96 * se],
                [y, y],
                color=BLUE,
                lw=2,
                solid_capstyle="round",
            )
            ax.plot(d, y, "o", color=BLUE, ms=7)
            ax.text(
                0.99,
                y,
                f"{d:+.2f}",
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
            )
        ax.axvline(0, color=INK, lw=1)
        ax.text(
            0,
            len(order) - 0.33,
            "same as 1/N",
            ha="center",
            va="bottom",
            fontsize=9.5,
            color=MUTED,
            bbox={"fc": "white", "ec": "none", "pad": 1},
        )
        ax.set_title(f"{title}\n", loc="left", fontsize=12, fontweight="bold")
        ax.text(0, 1.03, first, transform=ax.transAxes, color=MUTED, fontsize=10)
        ax.set_yticks(range(len(order)), list(reversed(order)))
        ax.set_ylim(-0.6, len(order))
        ax.set_xlim(-0.68, 0.62)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_xlabel("Annualized Sharpe ratio minus 1/N's", color=MUTED)
    fig.suptitle(
        "No optimizer reliably beat 1/N, before or after 2004",
        x=0.02,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    fig.text(
        0.02,
        0.905,
        "49 US industries, after 10 bps costs. Dots are estimates, bars are 95% intervals, not adjusted for testing six methods at once.",
        color=MUTED,
    )
    fig.text(0.02, 0.015, SOURCE, color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(results / "chart_sharpe_gap.png", dpi=180, facecolor="white")


def cost_chart(results: Path) -> None:
    """Sharpe ratio against trading cost, December 2004 onward."""
    lines = {
        "Min-variance, shrunk": BLUE,
        "HRP": ORANGE,
        "1/N": INK,
        "Min-variance, long/short": AQUA,
    }
    bps = np.arange(0, 51)
    fig, ax = plt.subplots(figsize=(11, 5.6))
    for name, color in lines.items():
        slug = name.replace("/", "-").replace(" ", "_").replace(",", "")
        f = pd.read_csv(
            results / f"returns_49_{slug}.csv", index_col=0, parse_dates=True
        ).loc["2004-12":]
        y = []
        for b in bps:
            x = f["gross"] - f["turnover"] * float(b) / 1e4 - f["rf"]
            y.append(x.mean() / x.std() * np.sqrt(12))
        ax.plot(bps, y, color=color, lw=2.6 if name == "1/N" else 2)
        nudge = {"HRP": 0.004, "1/N": -0.004}.get(name, 0)
        ax.text(
            50.8,
            y[-1] + nudge,
            name,
            va="center",
            color=INK,
            fontweight="bold" if name == "1/N" else None,
        )
    ax.set_xlim(0, 50)
    ax.set_xlabel("Cost per unit of weight traded (basis points, one way)", color=MUTED)
    ax.set_ylabel("Annualized Sharpe ratio", color=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.tick_params(length=0, colors=MUTED)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.suptitle(
        "Costs barely touch long-only methods and sink the long/short one",
        x=0.02,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    fig.text(
        0.02, 0.905, "49 US industries, December 2004 to October 2026.", color=MUTED
    )
    fig.text(0.02, 0.015, SOURCE, color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 0.99, 0.97))
    fig.savefig(results / "chart_costs.png", dpi=180, facecolor="white")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    folder = ap.parse_args().results
    gap_chart(folder)
    cost_chart(folder)
