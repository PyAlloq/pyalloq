"""Does 1/N still beat optimized portfolios?

Replicates the core experiment of DeMiguel, Garlappi & Uppal (2009) on Kenneth
French industry portfolios, then extends it past the paper's last data point
(November 2004). Every number and chart in the article comes from this file.

    pip install pyalloq==0.1.30
    python replicate_1n.py            # downloads the data on first run
    python replicate_1n.py --out DIR  # where results and charts are written

Research and education only. Nothing here is investment advice.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

import pyalloq as pq
import pyalloq_backtest.engine as engine
from pyalloq import (
    HRPAllocator,
    LedoitWolfShrinkage,
    MarkowitzAllocator,
    ObjectiveFunction,
    RiskParityAllocator,
    StrategyPipeline,
)
from pyalloq.classical import EqualWeightAllocator
from pyalloq.classical.estimators.covariance.empirical import EmpiricalCovariance
from pyalloq.classical.estimators.returns.classical.mean import (
    MeanHistoricalReturnEstimator,
)
from pyalloq.classical.optimizers.naive import RandomAllocator
from pyalloq_backtest.metrics import apply_holm_bonferroni, ledoit_wolf_sharpe_diff
from pyalloq_backtest.overfitting import PBOEvaluator
from pyalloq_core.data import MarketData
from pyalloq_core.interfaces import (
    BaseAllocator,
    BaseCovarianceEstimator,
    BaseReturnEstimator,
)
from pyalloq_core.results import OptimizationResult

PAPER_END = "2004-11-30"  # last month in the original study
WINDOW = 120  # months of returns per estimate, as in the paper
BPS = 10.0  # one-way cost for the headline table
N_RANDOM = 100


# pyalloq 0.1.30 cannot build its tear sheet for a portfolio that loses more than
# 100% (it raises TypeError on a complex number), and textbook long/short
# mean-variance can do that. This script computes its own statistics from the
# engine's returns, so the tear sheet is switched off.
engine.MetricsTearSheet.generate = staticmethod(  # type: ignore[method-assign]
    lambda *a, **k: pd.DataFrame()
)


# --- strategies -------------------------------------------------------------


def mean_rf(data: MarketData) -> float:
    """Average annualized T-bill rate over the window (its first row is only a base price)."""
    if isinstance(data.risk_free_rate, pd.Series):
        return float(data.risk_free_rate.iloc[1:].mean())
    return float(data.risk_free_rate)


class BayesSteinMean(BaseReturnEstimator):
    """Jorion (1986): shrink sample means toward the minimum-variance portfolio's mean.

    pyalloq 0.1.30's JamesSteinReturnEstimator leaves the sample size out of the
    shrinkage weight, so with 120 months it shrinks far too hard. Hence this one.
    """

    def estimate(self, data: MarketData, **kwargs) -> pd.Series:
        r = data.prices.pct_change().dropna()
        t, n = r.shape
        mu, inv = (
            r.mean().to_numpy(),
            np.linalg.inv(r.cov().to_numpy() * (t - 1) / (t - n - 2)),
        )
        grand = inv.sum(axis=0) @ mu / inv.sum()
        d = mu - grand
        w = (n + 2) / ((n + 2) + t * d @ inv @ d)
        return pd.Series(12 * ((1 - w) * mu + w * grand), index=r.columns)


class ClosedFormLongShort(BaseAllocator):
    """The paper's unconstrained rules: S^-1 mu / |1'S^-1 mu| and S^-1 1 / 1'S^-1 1."""

    def __init__(self, use_mean: bool) -> None:
        super().__init__([])
        self.use_mean = use_mean

    def allocate(self, data, cov_matrix=None, expected_returns=None, **kwargs):
        target = np.ones(len(cov_matrix))
        if self.use_mean:
            target = expected_returns.to_numpy() - mean_rf(data)
        raw = np.linalg.solve(cov_matrix.to_numpy(), target)
        weights = pd.Series(raw / abs(raw.sum()), index=cov_matrix.columns)
        return OptimizationResult(weights=weights, status="CLOSED_FORM")


class MaxSharpeOrCash(MarkowitzAllocator):
    """Long-only max Sharpe. Holds T-bills when no asset's estimate beats them."""

    def allocate(self, data, cov_matrix=None, expected_returns=None, **kwargs):
        rf = mean_rf(data)
        data = replace(data, risk_free_rate=rf)
        if (expected_returns <= rf).all():
            zeros = pd.Series(0.0, index=cov_matrix.columns)
            return OptimizationResult(weights=zeros, status="CASH")
        return super().allocate(
            data, cov_matrix=cov_matrix, expected_returns=expected_returns, **kwargs
        )


def build(name: str) -> StrategyPipeline:
    # Annualization is fixed at 12 so pandas does not re-infer it every month.
    mean = partial(MeanHistoricalReturnEstimator, frequency=12)
    sample = partial(EmpiricalCovariance, annualization_factor=12)
    shrunk = partial(LedoitWolfShrinkage, annualization_factor=12)
    sharpe, minvol = ObjectiveFunction.MAX_SHARPE, ObjectiveFunction.MIN_VOLATILITY
    if name.startswith("random"):
        dice = RandomAllocator(seed=int(name[6:]))
        dice.requires_returns = dice.requires_cov = False  # type: ignore[misc]  # nothing to estimate
        return StrategyPipeline(dice)
    specs: dict[
        str,
        tuple[
            BaseAllocator,
            Callable[[], BaseReturnEstimator],
            Callable[[], BaseCovarianceEstimator],
        ],
    ] = {
        "1/N": (EqualWeightAllocator(), mean, sample),
        "Mean-variance, long/short": (ClosedFormLongShort(True), mean, sample),
        "Mean-variance, long-only": (MaxSharpeOrCash(objective=sharpe), mean, sample),
        "Mean-variance, shrunk": (
            MaxSharpeOrCash(objective=sharpe),
            BayesSteinMean,
            shrunk,
        ),
        "Min-variance, long/short": (ClosedFormLongShort(False), mean, sample),
        "Min-variance, shrunk": (MarkowitzAllocator(objective=minvol), mean, shrunk),
        "Risk parity": (RiskParityAllocator(), mean, shrunk),
        "HRP": (HRPAllocator(), mean, shrunk),
    }
    alloc, mu, cov = specs[name]
    return StrategyPipeline(alloc, mu(), cov())


STRATEGIES = [
    "1/N",
    "Risk parity",
    "HRP",
    "Min-variance, shrunk",
    "Min-variance, long/short",
    "Mean-variance, shrunk",
    "Mean-variance, long-only",
    "Mean-variance, long/short",
]


# --- data -------------------------------------------------------------------


def load(universe: str) -> MarketData:
    """Monthly value-weighted total returns, as wealth indices, plus the T-bill rate."""
    if universe == "11":
        # The first row is only the base price, so returns start in July 1963.
        md = pq.load_fama_french_industries(
            10, freq="monthly", start="1963-06-30", factors="ff3"
        )
        mkt = md.features["ff3_factors"]["Mkt-RF"] + md.risk_free_rate / 12
        prices = md.prices.assign(Market=100 * (1 + mkt).cumprod())
        return MarketData.from_prices(prices, risk_free_rate=md.risk_free_rate)
    # All 49 industries have data from July 1969 onward.
    md = pq.load_fama_french_industries(
        49, freq="monthly", start="1969-07-31", factors="ff3"
    )
    return MarketData.from_prices(md.prices, risk_free_rate=md.risk_free_rate)


# --- experiment -------------------------------------------------------------


def run_one(
    job: tuple[str, str, int],
) -> tuple[tuple[str, str, int], pd.DataFrame, pd.DataFrame]:
    universe, name, window = job
    data = load(universe)
    # WINDOW returns need WINDOW + 1 prices.
    res = pq.backtest(
        data, build(name), rebalance="ME", lookback=window + 1, cost_bps=BPS
    )
    assert res.turnover is not None
    assert isinstance(data.risk_free_rate, pd.Series)
    frame = pd.DataFrame(
        {
            "gross": res.gross_returns,
            "turnover": res.turnover.reindex(res.returns.index),
            "net": res.returns,
            "rf": data.risk_free_rate.reindex(res.returns.index) / 12,
        }
    )
    return job, frame, res.weights.reindex(res.returns.index)


def excess(frame: pd.DataFrame, bps: float = BPS) -> pd.Series:
    """Net excess return. Weights never depend on costs, so any bps level is exact."""
    return frame["gross"] - frame["turnover"] * bps / 1e4 - frame["rf"]


def sharpe(x: pd.Series) -> float:
    return float(x.mean() / x.std() * np.sqrt(12))


def breakeven_bps(frame: pd.DataFrame, bench: pd.DataFrame) -> float | None:
    """Cost at which the strategy's Sharpe falls to 1/N's (None if it starts below)."""
    grid = np.arange(0, 1001)
    gap = np.array(
        [
            sharpe(excess(frame, float(b))) - sharpe(excess(bench, float(b)))
            for b in grid
        ]
    )
    if gap[0] <= 0:
        return None
    below = np.flatnonzero(gap <= 0)
    return float(grid[below[0]]) if len(below) else float("inf")


def table(runs: dict[str, pd.DataFrame], start=None, end=None) -> pd.DataFrame:
    cut = {k: v.loc[start:end] for k, v in runs.items()}
    bench = excess(cut["1/N"])
    tests = {
        k: ledoit_wolf_sharpe_diff(excess(v), bench, ann_factor=12)
        for k, v in cut.items()
        if k != "1/N"
    }
    tests = apply_holm_bonferroni(tests)
    rows = {}
    for k, v in cut.items():
        x = excess(v)
        wealth = (1 + v["net"]).cumprod()
        rows[k] = {
            "sharpe_gross": sharpe(excess(v, 0)),
            "sharpe": sharpe(x),
            "sharpe_30bps": sharpe(excess(v, 30)),
            "monthly_sharpe_gross": sharpe(excess(v, 0)) / np.sqrt(12),
            "ann_excess": x.mean() * 12,
            "ann_vol": x.std() * np.sqrt(12),
            "max_dd": (wealth / wealth.cummax().clip(lower=1) - 1).min(),
            "monthly_turnover": v["turnover"].mean(),
            "worst_month": v["net"].min(),
            "breakeven_bps": breakeven_bps(v, cut["1/N"]) if k != "1/N" else None,
            "diff_vs_1n": tests[k].diff if k in tests else 0.0,
            "diff_se": tests[k].se_hac if k in tests else None,
            "p_vs_1n": tests[k].p_value if k in tests else None,
            "p_holm": tests[k].holm_adjusted_p_value if k in tests else None,
            # Years of data for 80% power to detect the observed gap at the 5% level.
            "years_needed": len(v) / 12 * (2.80 * tests[k].se_hac / tests[k].diff) ** 2
            if k in tests
            else None,
            "months": len(v),
        }
    return pd.DataFrame(rows).T


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    for u in ("11", "49"):  # fill the cache once before the workers start
        d = load(u)
        print(u, d.prices.shape, d.prices.index[0].date(), d.prices.index[-1].date())

    jobs = [(u, s, WINDOW) for u in ("11", "49") for s in STRATEGIES]
    jobs += [(u, s, w) for u in ("11", "49") for s in STRATEGIES for w in (60, 240)]
    jobs += [(u, f"random{i}", WINDOW) for u in ("11", "49") for i in range(N_RANDOM)]
    jobs.sort(key=lambda j: (j[1] != "HRP", j[0]))  # slowest first
    frames, weights = {}, {}
    with ProcessPoolExecutor(args.workers) as pool:
        for job, frame, w in pool.map(run_one, jobs):
            frames[job], weights[job] = frame, w

    summary: dict = {"pyalloq": "0.1.30", "bps": BPS}
    for u in ("11", "49"):
        runs = {s: frames[u, s, WINDOW] for s in STRATEGIES}
        for label, (a, b) in {
            "full": (None, None),
            "paper": (None, PAPER_END),
            "after": ("2004-12-01", None),
        }.items():
            t = table(runs, a, b)
            t.to_csv(args.out / f"table_{u}_{label}.csv")
            print(f"\n=== {u} assets, {label} ===")
            print(t.astype(float).round(3).to_string())
            rnd = [
                sharpe(excess(frames[u, f"random{i}", WINDOW].loc[a:b]))
                for i in range(N_RANDOM)
            ]
            summary[f"random_{u}_{label}"] = np.percentile(rnd, [5, 50, 95]).tolist()
            x = pd.DataFrame({k: excess(v.loc[a:b]) for k, v in runs.items()})
            summary[f"pbo_{u}_{label}"] = (
                PBOEvaluator(n_partitions=16).evaluate_cscv(x).pbo
            )
            summary[f"first_last_{u}_{label}"] = [
                str(x.index[0].date()),
                str(x.index[-1].date()),
            ]

        rob = pd.DataFrame(
            {
                (w, p): {
                    s: sharpe(
                        excess(
                            frames[u, s, w].loc[
                                max(a, frames[u, "1/N", 240].index[0]) : b
                            ]
                        )
                    )
                    for s in STRATEGIES
                }
                for w in (60, 120, 240)
                for p, a, b in (
                    ("paper", pd.Timestamp("1900-01-31"), pd.Timestamp(PAPER_END)),
                    ("after", pd.Timestamp("2004-12-01"), None),
                )
            }
        )
        rob.to_csv(args.out / f"windows_{u}.csv")
        print(f"\n=== {u} assets, Sharpe by estimation window (common dates) ===")
        print(rob.round(3).to_string())
        for s in STRATEGIES:
            frames[u, s, WINDOW].to_csv(
                args.out
                / f"returns_{u}_{s.replace('/', '-').replace(' ', '_').replace(',', '')}.csv"
            )
            w = weights[u, s, WINDOW]
            summary[f"weights_{u}_{s}"] = {
                "max_abs": float(w.abs().max().max()),
                "median_gross": float(w.abs().sum(axis=1).median()),
                "median_effective_n": float(
                    (1 / (w**2).sum(axis=1).clip(lower=1e-9)).median()
                ),
                "cash_months": int((w.abs().sum(axis=1) < 1e-6).sum()),
            }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
