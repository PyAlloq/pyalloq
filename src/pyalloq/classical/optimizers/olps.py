"""Distribution-free Online Portfolio Selection (OLPS) with stateless window replay."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar, Literal

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.interfaces import BaseAllocator
from pyalloq_core.meta import _project_simplex
from pyalloq_core.results import OptimizationResult

from pyalloq.classical.optimizers._constraints import project_weights_onto_constraints

OLPSStrategy = Literal["universal", "eg", "ons", "olmar", "pamr"]


def _project_simplex_mahalanobis(
    q: np.ndarray,
    A: np.ndarray,
    *,
    max_iter: int = 80,
    tol: float = 1e-8,
) -> np.ndarray:
    """Solve argmin_{b in Delta^N} 0.5 (b - q)^T A (b - q) via Nesterov FISTA."""
    n = len(q)
    if n == 0:
        return q.copy()
    if n == 1:
        return np.ones(1, dtype=np.float64)

    A_sym = 0.5 * (A + A.T)
    eigvals = np.linalg.eigvalsh(A_sym)
    lip = max(float(np.max(eigvals)), 1e-6)
    step = 1.0 / lip

    x = _project_simplex(q)
    y = x.copy()
    t = 1.0
    for _ in range(max_iter):
        grad = A_sym @ (y - q)
        x_next = _project_simplex(y - step * grad)
        if float(np.linalg.norm(x_next - x, ord=1)) <= tol:
            return x_next
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        y = x_next + ((t - 1.0) / t_next) * (x_next - x)
        x = x_next
        t = t_next
    return x


class OLPSAllocator(BaseAllocator):
    """Stateless-window Online Portfolio Selection (OLPS) allocator.

    Implements five distribution-free online convex optimization algorithms
    operating directly on asset price relatives ``x_t = P_t / P_{t-1}`` without
    estimating ``mu`` or ``Sigma``:

    - ``"universal"``: Cover's Universal Portfolio (Monte Carlo Dirichlet wealth-weighted)
    - ``"eg"``: Helmbold et al. (1998) Exponentiated Gradient
    - ``"ons"``: Agarwal, Hazan, Kale & Schapire (2006) Online Newton Step
    - ``"olmar"``: Li & Hoi (2012) On-Line Moving Average Reversion
    - ``"pamr"``: Li et al. (2012) Passive-Aggressive Mean Reversion

    Strictly stateless across ``allocate()`` calls: each call replays causally
    from ``b_0 = 1/N`` over ``prices.iloc[-lookback:]``, preserving exact fold
    order-independence under ``CPCVSplitter``.
    """

    requires_cov: ClassVar[bool] = False
    requires_returns: ClassVar[bool] = False

    def __init__(
        self,
        tickers: list[str] | None = None,
        *,
        strategy: OLPSStrategy = "ons",
        lookback: int | None = 126,
        eg_eta: float = 0.05,
        ons_eta: float = 0.0,
        ons_beta: float = 1.0,
        ons_delta: float = 0.125,
        olmar_window: int = 5,
        olmar_epsilon: float = 10.0,
        pamr_epsilon: float = 0.5,
        pamr_c: float = 500.0,
        universal_n_samples: int = 2000,
        seed: int = 42,
        weight_bounds: tuple[float, float] | Mapping[str, tuple[float, float]] = (
            0.0,
            1.0,
        ),
        max_turnover: float | None = None,
        sector_mapper: Mapping[str, str] | pd.Series | None = None,
        sector_lower: Mapping[str, float] | None = None,
        sector_upper: Mapping[str, float] | None = None,
    ) -> None:
        valid: tuple[OLPSStrategy, ...] = ("universal", "eg", "ons", "olmar", "pamr")
        if strategy not in valid:
            raise ValueError(
                f"Unsupported OLPS strategy {strategy!r}. Choose from {valid}."
            )
        if lookback is not None and int(lookback) < 2:
            raise ValueError("`lookback` must be >= 2 when specified.")
        if eg_eta <= 0.0:
            raise ValueError("`eg_eta` must be > 0.")
        if not (0.0 <= ons_eta < 1.0):
            raise ValueError("`ons_eta` must lie in [0, 1).")
        if ons_beta <= 0.0 or ons_delta <= 0.0:
            raise ValueError("`ons_beta` and `ons_delta` must be > 0.")
        if olmar_window < 2 or olmar_epsilon < 1.0:
            raise ValueError("`olmar_window` must be >= 2 and `olmar_epsilon` >= 1.0.")
        if pamr_epsilon < 0.0 or pamr_c <= 0.0:
            raise ValueError("`pamr_epsilon` must be >= 0 and `pamr_c` > 0.")
        if universal_n_samples < 10:
            raise ValueError("`universal_n_samples` must be >= 10.")

        super().__init__(tickers or [])
        self.strategy: OLPSStrategy = strategy
        self.lookback = int(lookback) if lookback is not None else None
        self.eg_eta = float(eg_eta)
        self.ons_eta = float(ons_eta)
        self.ons_beta = float(ons_beta)
        self.ons_delta = float(ons_delta)
        self.olmar_window = int(olmar_window)
        self.olmar_epsilon = float(olmar_epsilon)
        self.pamr_epsilon = float(pamr_epsilon)
        self.pamr_c = float(pamr_c)
        self.universal_n_samples = int(universal_n_samples)
        self.seed = int(seed)
        self.weight_bounds = weight_bounds
        self.max_turnover = max_turnover
        self.sector_mapper = sector_mapper
        self.sector_lower = sector_lower
        self.sector_upper = sector_upper

    def _run_universal(self, rels: np.ndarray) -> tuple[np.ndarray, float]:
        t_len, n = rels.shape
        rng = np.random.default_rng(self.seed)
        candidates = rng.dirichlet(
            np.ones(n, dtype=np.float64), size=self.universal_n_samples
        )
        port_rels = np.clip(candidates @ rels.T, 1e-8, None)  # (M, T)
        log_wealth = np.sum(np.log(port_rels), axis=1)  # (M,)
        log_wealth_shifted = log_wealth - float(np.max(log_wealth))
        probs = np.exp(log_wealth_shifted)
        probs = probs / float(np.sum(probs))
        w = probs @ candidates
        w = _project_simplex(w)
        avg_log_growth = float(np.sum(probs * log_wealth)) / max(1, t_len)
        return w, avg_log_growth

    def _run_eg(self, rels: np.ndarray) -> tuple[np.ndarray, float]:
        t_len, n = rels.shape
        b = np.full(n, 1.0 / n, dtype=np.float64)
        total_log = 0.0
        for t in range(t_len):
            x_t = rels[t]
            denom = max(float(np.dot(b, x_t)), 1e-8)
            total_log += float(np.log(denom))
            exponent = self.eg_eta * (x_t / denom)
            exponent = exponent - float(np.max(exponent))
            b_next = b * np.exp(np.clip(exponent, -50.0, 0.0))
            s = float(np.sum(b_next))
            b = b_next / s if s > 1e-12 else np.full(n, 1.0 / n, dtype=np.float64)
        return b, total_log / max(1, t_len)

    def _run_ons(self, rels: np.ndarray) -> tuple[np.ndarray, float]:
        t_len, n = rels.shape
        b = np.full(n, 1.0 / n, dtype=np.float64)
        A = max(self.ons_delta, 1e-4) * np.eye(n, dtype=np.float64)
        g = np.zeros(n, dtype=np.float64)
        uniform = np.full(n, 1.0 / n, dtype=np.float64)
        total_log = 0.0
        for t in range(t_len):
            x_t = rels[t]
            denom = max(float(np.dot(b, x_t)), 1e-8)
            total_log += float(np.log(denom))
            r_t = x_t / denom
            A = A + np.outer(r_t, r_t)
            g = g + r_t
            q_t = (
                np.linalg.solve(A + 1e-6 * np.eye(n, dtype=np.float64), g)
                / self.ons_beta
            )
            proj = _project_simplex_mahalanobis(q_t, A)
            b = (1.0 - self.ons_eta) * proj + self.ons_eta * uniform
        return _project_simplex(b), total_log / max(1, t_len)

    def _run_olmar(
        self, prices_arr: np.ndarray, rels: np.ndarray
    ) -> tuple[np.ndarray, float]:
        t_len, n = rels.shape
        b = np.full(n, 1.0 / n, dtype=np.float64)
        total_log = 0.0
        # prices_arr has shape (T + 1, N); rels[t] = prices_arr[t + 1] / prices_arr[t]
        for t in range(t_len):
            total_log += float(np.log(max(float(np.dot(b, rels[t])), 1e-8)))
            p_idx = t + 1
            win_start = max(0, p_idx - self.olmar_window + 1)
            sma = np.mean(prices_arr[win_start : p_idx + 1], axis=0)
            p_curr = np.clip(prices_arr[p_idx], 1e-12, None)
            x_hat = np.clip(sma / p_curr, 1e-6, 100.0)
            v = x_hat - float(np.mean(x_hat))
            v_norm2 = float(np.dot(v, v))
            if v_norm2 > 1e-12:
                gap = self.olmar_epsilon - float(np.dot(b, x_hat))
                lam = max(0.0, gap / v_norm2)
                b = _project_simplex(b + lam * v)
        return b, total_log / max(1, t_len)

    def _run_pamr(self, rels: np.ndarray) -> tuple[np.ndarray, float]:
        t_len, n = rels.shape
        b = np.full(n, 1.0 / n, dtype=np.float64)
        total_log = 0.0
        reg_term = 1.0 / (2.0 * self.pamr_c)
        for t in range(t_len):
            x_t = rels[t]
            port_rel = max(float(np.dot(b, x_t)), 1e-8)
            total_log += float(np.log(port_rel))
            loss = max(0.0, port_rel - self.pamr_epsilon)
            if loss > 0.0:
                v = x_t - float(np.mean(x_t))
                tau = loss / (float(np.dot(v, v)) + reg_term + 1e-12)
                b = _project_simplex(b - tau * v)
        return b, total_log / max(1, t_len)

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        assets = list(data.prices.columns)
        n = len(assets)
        current_weights: pd.Series | None = kwargs.get("current_weights")

        prices_df = data.prices.iloc[-self.lookback :] if self.lookback else data.prices
        prices_df = prices_df.ffill().bfill()
        prices_arr = np.clip(prices_df.to_numpy(dtype=np.float64), 1e-12, None)

        if len(prices_arr) < 2:
            raw_w = np.full(n, 1.0 / max(1, n), dtype=np.float64)
            return OptimizationResult(
                name=f"OLPS_{self.strategy.upper()}",
                weights=pd.Series(raw_w, index=assets),
                status="FALLBACK_EQUAL_WEIGHT",
                metadata={"strategy": self.strategy, "n_steps_replayed": 0},
            )

        rels = np.clip(prices_arr[1:] / prices_arr[:-1], 1e-6, 100.0)
        if self.strategy == "universal":
            raw_w, avg_log = self._run_universal(rels)
        elif self.strategy == "eg":
            raw_w, avg_log = self._run_eg(rels)
        elif self.strategy == "ons":
            raw_w, avg_log = self._run_ons(rels)
        elif self.strategy == "olmar":
            raw_w, avg_log = self._run_olmar(prices_arr, rels)
        else:
            raw_w, avg_log = self._run_pamr(rels)

        has_custom_constraints = (
            self.weight_bounds != (0.0, 1.0)
            or (self.max_turnover is not None and current_weights is not None)
            or bool(self.sector_lower)
            or bool(self.sector_upper)
        )
        proj_status: str | None = None
        if has_custom_constraints:
            raw_w, proj_status = project_weights_onto_constraints(
                raw_w,
                assets,
                data,
                weight_bounds=self.weight_bounds,
                fully_invested=True,
                max_turnover=self.max_turnover,
                current_weights=current_weights,
                sector_mapper=self.sector_mapper,
                sector_lower=self.sector_lower,
                sector_upper=self.sector_upper,
            )

        return OptimizationResult(
            name=f"OLPS_{self.strategy.upper()}",
            weights=pd.Series(raw_w, index=assets),
            status=proj_status or f"OPTIMAL_OLPS_{self.strategy.upper()}",
            metadata={
                "strategy": self.strategy,
                "n_steps_replayed": len(rels),
                "cumulative_log_growth_in_window": float(avg_log * len(rels)),
                "mean_daily_log_growth_in_window": float(avg_log),
            },
        )


__all__ = ["OLPSAllocator", "OLPSStrategy"]
