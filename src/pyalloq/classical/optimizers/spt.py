"""Stochastic Portfolio Theory (SPT) & Functionally Generated Portfolios (Fernholz, 2002)."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.interfaces import BaseAllocator
from pyalloq_core.results import OptimizationResult

from pyalloq.classical.optimizers._constraints import project_weights_onto_constraints


def _compute_diversity_and_entropy(mu: np.ndarray, p: float) -> tuple[float, float]:
    pos = mu[mu > 1e-15]
    if len(pos) == 0:
        return 0.0, 0.0
    diversity_p = float(np.sum(pos**p) ** (1.0 / p))
    entropy = float(-np.sum(pos * np.log(pos)))
    return diversity_p, entropy


def _resolve_market_weights(
    data: MarketData,
    assets: list[str],
    *,
    market_cap_key: str = "market_cap",
    shares_key: str = "shares_outstanding",
    market_caps: pd.Series | None = None,
) -> tuple[np.ndarray | None, str]:
    """Resolve non-negative normalized market-cap weights without fabricating caps from prices."""
    raw: pd.Series | None = None
    source = "unavailable"

    if market_caps is not None:
        raw = market_caps.reindex(assets)
        source = "kwarg_market_caps"
    elif market_cap_key in data.features and not data.features[market_cap_key].empty:
        df_mc = data.features[market_cap_key].reindex(columns=assets)
        valid_rows = df_mc.dropna(how="all")
        if not valid_rows.empty:
            raw = valid_rows.iloc[-1]
            source = f"features.{market_cap_key}"
    elif (
        shares_key in data.features
        and not data.features[shares_key].empty
        and not data.prices.empty
    ):
        df_sh = data.features[shares_key].reindex(columns=assets)
        valid_rows = df_sh.dropna(how="all")
        if not valid_rows.empty:
            sh_last = valid_rows.iloc[-1]
            px_last = data.prices.reindex(columns=assets).iloc[-1]
            raw = sh_last.astype(float) * px_last.astype(float)
            source = f"features.{shares_key}*prices"
    elif (
        data.cross_sectional is not None
        and market_cap_key in data.cross_sectional.columns
    ):
        raw = data.cross_sectional[market_cap_key].reindex(assets)
        source = f"cross_sectional.{market_cap_key}"

    if raw is None:
        return None, "unavailable"

    vals = pd.to_numeric(raw, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    vals = np.where(np.isfinite(vals) & (vals > 0.0), vals, 0.0)
    total = float(np.sum(vals))
    if total <= 1e-12:
        return None, "unavailable"
    return vals / total, source


class _BaseSPTAllocator(BaseAllocator):
    """Shared PiT market-cap resolution and optional constraint projection for SPT FGPs."""

    requires_cov: ClassVar[bool] = False
    requires_returns: ClassVar[bool] = False

    def __init__(
        self,
        tickers: list[str] | None = None,
        *,
        market_cap_key: str = "market_cap",
        shares_key: str = "shares_outstanding",
        allow_equal_weight_fallback: bool = True,
        weight_bounds: tuple[float, float] | Mapping[str, tuple[float, float]] = (
            0.0,
            1.0,
        ),
        max_turnover: float | None = None,
        sector_mapper: Mapping[str, str] | pd.Series | None = None,
        sector_lower: Mapping[str, float] | None = None,
        sector_upper: Mapping[str, float] | None = None,
    ) -> None:
        super().__init__(tickers or [])
        self.market_cap_key = str(market_cap_key)
        self.shares_key = str(shares_key)
        self.allow_equal_weight_fallback = bool(allow_equal_weight_fallback)
        self.weight_bounds = weight_bounds
        self.max_turnover = max_turnover
        self.sector_mapper = sector_mapper
        self.sector_lower = sector_lower
        self.sector_upper = sector_upper

    def _has_nondefault_constraints(self, current_weights: pd.Series | None) -> bool:
        return (
            self.weight_bounds != (0.0, 1.0)
            or (self.max_turnover is not None and current_weights is not None)
            or bool(self.sector_lower)
            or bool(self.sector_upper)
        )

    def _maybe_project(
        self,
        raw_w: np.ndarray,
        assets: list[str],
        data: MarketData,
        current_weights: pd.Series | None,
    ) -> tuple[np.ndarray, str | None]:
        if not self._has_nondefault_constraints(current_weights):
            return raw_w, None
        proj_w, status = project_weights_onto_constraints(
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
        return proj_w, status

    def _resolve_mu_or_fallback(
        self,
        data: MarketData,
        assets: list[str],
        *,
        market_caps: pd.Series | None = None,
    ) -> tuple[np.ndarray | None, str]:
        mu, source = _resolve_market_weights(
            data,
            assets,
            market_cap_key=self.market_cap_key,
            shares_key=self.shares_key,
            market_caps=market_caps,
        )
        if mu is None:
            if not self.allow_equal_weight_fallback:
                raise ValueError(
                    f"SPT allocator requires market capitalization weights in "
                    f"data.features['{self.market_cap_key}'], "
                    f"data.features['{self.shares_key}'], or data.cross_sectional."
                )
            warnings.warn(
                "Market capitalization data unavailable; falling back to equal weights.",
                UserWarning,
                stacklevel=3,
            )
        return mu, source


class DiversityWeightedAllocator(_BaseSPTAllocator):
    """Fernholz Diversity-Weighted Portfolio (SPT FGP) with zero ``mu``/``Sigma`` estimation.

    Computes ``w_i = mu_i^p / sum_j mu_j^p`` for exponent ``p > 0``.
    ``p in (0, 1)`` harvests the volatility-pumping / rebalancing premium;
    ``p = 1`` recovers market-cap weighting; ``p -> 0`` approaches equal weighting.
    """

    def __init__(
        self,
        tickers: list[str] | None = None,
        *,
        p: float = 0.5,
        market_cap_key: str = "market_cap",
        shares_key: str = "shares_outstanding",
        allow_equal_weight_fallback: bool = True,
        weight_bounds: tuple[float, float] | Mapping[str, tuple[float, float]] = (
            0.0,
            1.0,
        ),
        max_turnover: float | None = None,
        sector_mapper: Mapping[str, str] | pd.Series | None = None,
        sector_lower: Mapping[str, float] | None = None,
        sector_upper: Mapping[str, float] | None = None,
    ) -> None:
        if p <= 0.0:
            raise ValueError("Diversity exponent `p` must be strictly positive.")
        super().__init__(
            tickers=tickers,
            market_cap_key=market_cap_key,
            shares_key=shares_key,
            allow_equal_weight_fallback=allow_equal_weight_fallback,
            weight_bounds=weight_bounds,
            max_turnover=max_turnover,
            sector_mapper=sector_mapper,
            sector_lower=sector_lower,
            sector_upper=sector_upper,
        )
        self.p = float(p)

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
        mu, source = self._resolve_mu_or_fallback(
            data, assets, market_caps=kwargs.get("market_caps")
        )
        if mu is None:
            raw_w = np.full(n, 1.0 / max(1, n), dtype=np.float64)
            proj_w, _ = self._maybe_project(raw_w, assets, data, current_weights)
            return OptimizationResult(
                name="DiversityWeighted",
                weights=pd.Series(proj_w, index=assets),
                status="FALLBACK_EQUAL_WEIGHT",
                metadata={"p": self.p, "market_cap_source": source},
            )

        powered = np.where(mu > 0.0, mu**self.p, 0.0)
        raw_w = powered / float(np.sum(powered))
        proj_w, proj_status = self._maybe_project(raw_w, assets, data, current_weights)
        div_p, entropy = _compute_diversity_and_entropy(mu, self.p)

        return OptimizationResult(
            name="DiversityWeighted",
            weights=pd.Series(proj_w, index=assets),
            status=proj_status or "OPTIMAL_SPT_DIVERSITY",
            metadata={
                "p": self.p,
                "diversity_p": div_p,
                "shannon_entropy": entropy,
                "market_cap_source": source,
            },
        )


class EntropyWeightedAllocator(_BaseSPTAllocator):
    """Fernholz Entropy-Generated Portfolio (SPT FGP).

    Generates portfolio weights from market-cap Shannon entropy
    ``S(mu) = -sum_i mu_i log(mu_i)`` via
    ``w_i = mu_i * (c - log(mu_i)) / (S(mu) + c)`` for ``c >= 0``.
    """

    def __init__(
        self,
        tickers: list[str] | None = None,
        *,
        c: float = 0.0,
        market_cap_key: str = "market_cap",
        shares_key: str = "shares_outstanding",
        allow_equal_weight_fallback: bool = True,
        weight_bounds: tuple[float, float] | Mapping[str, tuple[float, float]] = (
            0.0,
            1.0,
        ),
        max_turnover: float | None = None,
        sector_mapper: Mapping[str, str] | pd.Series | None = None,
        sector_lower: Mapping[str, float] | None = None,
        sector_upper: Mapping[str, float] | None = None,
    ) -> None:
        if c < 0.0:
            raise ValueError("Entropy damping constant `c` must be >= 0.")
        super().__init__(
            tickers=tickers,
            market_cap_key=market_cap_key,
            shares_key=shares_key,
            allow_equal_weight_fallback=allow_equal_weight_fallback,
            weight_bounds=weight_bounds,
            max_turnover=max_turnover,
            sector_mapper=sector_mapper,
            sector_lower=sector_lower,
            sector_upper=sector_upper,
        )
        self.c = float(c)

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
        mu, source = self._resolve_mu_or_fallback(
            data, assets, market_caps=kwargs.get("market_caps")
        )
        if mu is None:
            raw_w = np.full(n, 1.0 / max(1, n), dtype=np.float64)
            proj_w, _ = self._maybe_project(raw_w, assets, data, current_weights)
            return OptimizationResult(
                name="EntropyWeighted",
                weights=pd.Series(proj_w, index=assets),
                status="FALLBACK_EQUAL_WEIGHT",
                metadata={"c": self.c, "market_cap_source": source},
            )

        _, entropy = _compute_diversity_and_entropy(mu, 0.5)
        denom = entropy + self.c
        if denom <= 1e-12:
            raw_w = mu.copy()
        else:
            raw_w = np.zeros(n, dtype=np.float64)
            pos_mask = mu > 1e-15
            raw_w[pos_mask] = mu[pos_mask] * (self.c - np.log(mu[pos_mask])) / denom
            raw_w = np.maximum(0.0, raw_w)
            raw_w = raw_w / float(np.sum(raw_w))

        proj_w, proj_status = self._maybe_project(raw_w, assets, data, current_weights)
        return OptimizationResult(
            name="EntropyWeighted",
            weights=pd.Series(proj_w, index=assets),
            status=proj_status or "OPTIMAL_SPT_ENTROPY",
            metadata={
                "c": self.c,
                "shannon_entropy": entropy,
                "market_cap_source": source,
            },
        )


class RankBasedFGPAllocator(_BaseSPTAllocator):
    """Rank-based Functionally Generated Portfolio over market-cap order statistics.

    Retains the largest ``top_k`` assets by market capitalization (or all assets
    when ``top_k is None``) and weights them proportionally to ``mu_(k)^exponent``.
    """

    def __init__(
        self,
        tickers: list[str] | None = None,
        *,
        top_k: int | None = None,
        exponent: float = 0.5,
        market_cap_key: str = "market_cap",
        shares_key: str = "shares_outstanding",
        allow_equal_weight_fallback: bool = True,
        weight_bounds: tuple[float, float] | Mapping[str, tuple[float, float]] = (
            0.0,
            1.0,
        ),
        max_turnover: float | None = None,
        sector_mapper: Mapping[str, str] | pd.Series | None = None,
        sector_lower: Mapping[str, float] | None = None,
        sector_upper: Mapping[str, float] | None = None,
    ) -> None:
        if top_k is not None and int(top_k) < 1:
            raise ValueError("`top_k` must be >= 1 when specified.")
        if exponent < 0.0:
            raise ValueError("`exponent` must be >= 0.")
        super().__init__(
            tickers=tickers,
            market_cap_key=market_cap_key,
            shares_key=shares_key,
            allow_equal_weight_fallback=allow_equal_weight_fallback,
            weight_bounds=weight_bounds,
            max_turnover=max_turnover,
            sector_mapper=sector_mapper,
            sector_lower=sector_lower,
            sector_upper=sector_upper,
        )
        self.top_k = int(top_k) if top_k is not None else None
        self.exponent = float(exponent)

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
        mu, source = self._resolve_mu_or_fallback(
            data, assets, market_caps=kwargs.get("market_caps")
        )
        if mu is None:
            raw_w = np.full(n, 1.0 / max(1, n), dtype=np.float64)
            proj_w, _ = self._maybe_project(raw_w, assets, data, current_weights)
            return OptimizationResult(
                name="RankBasedFGP",
                weights=pd.Series(proj_w, index=assets),
                status="FALLBACK_EQUAL_WEIGHT",
                metadata={
                    "top_k": self.top_k,
                    "exponent": self.exponent,
                    "market_cap_source": source,
                },
            )

        k_eff = min(self.top_k, n) if self.top_k is not None else n
        ranked_idx = np.argsort(-mu, kind="mergesort")[:k_eff]
        raw_w = np.zeros(n, dtype=np.float64)
        selected_mu = mu[ranked_idx]
        pos = selected_mu > 0.0
        if np.any(pos):
            if self.exponent == 0.0:
                raw_w[ranked_idx[pos]] = 1.0
            else:
                raw_w[ranked_idx[pos]] = selected_mu[pos] ** self.exponent
            raw_w = raw_w / float(np.sum(raw_w))
        else:
            raw_w[ranked_idx] = 1.0 / float(len(ranked_idx))

        proj_w, proj_status = self._maybe_project(raw_w, assets, data, current_weights)
        return OptimizationResult(
            name="RankBasedFGP",
            weights=pd.Series(proj_w, index=assets),
            status=proj_status or "OPTIMAL_SPT_RANK",
            metadata={
                "top_k_active": int(np.sum(raw_w > 1e-12)),
                "exponent": self.exponent,
                "top_k_market_share": float(np.sum(selected_mu)),
                "market_cap_source": source,
            },
        )


class MarketDiversityDiagnostic:
    """Computes Fernholz market diversity, Shannon entropy, and excess growth rate."""

    @staticmethod
    def compute(
        data: MarketData,
        *,
        weights_history: pd.DataFrame | None = None,
        p: float = 0.5,
        window: int = 60,
        annualization_factor: float = 252.0,
        market_cap_key: str = "market_cap",
    ) -> pd.DataFrame:
        if p <= 0.0:
            raise ValueError("Diversity exponent `p` must be strictly positive.")
        if window < 2:
            raise ValueError("`window` must be >= 2.")

        idx = data.prices.index
        assets = list(data.prices.columns)
        t_len = len(idx)
        n_assets = len(assets)

        if market_cap_key in data.features and not data.features[market_cap_key].empty:
            mc_df = (
                data.features[market_cap_key]
                .reindex(index=idx, columns=assets)
                .fillna(0.0)
                .clip(lower=0.0)
            )
            mc_arr = mc_df.to_numpy(dtype=np.float64)
        elif (
            data.cross_sectional is not None
            and market_cap_key in data.cross_sectional.columns
        ):
            static_mc = (
                pd.to_numeric(
                    data.cross_sectional[market_cap_key].reindex(assets),
                    errors="coerce",
                )
                .fillna(0.0)
                .clip(lower=0.0)
                .to_numpy(dtype=np.float64)
            )
            mc_arr = np.tile(static_mc, (t_len, 1))
        else:
            mc_arr = np.full(
                (t_len, n_assets), 1.0 / max(1, n_assets), dtype=np.float64
            )

        row_sums = np.sum(mc_arr, axis=1, keepdims=True)
        mu_arr = np.where(
            row_sums > 1e-12,
            mc_arr / np.where(row_sums > 1e-12, row_sums, 1.0),
            np.nan,
        )

        div_arr = np.full(t_len, np.nan, dtype=np.float64)
        ent_arr = np.full(t_len, np.nan, dtype=np.float64)
        top1_arr = np.full(t_len, np.nan, dtype=np.float64)

        for t in range(t_len):
            row = mu_arr[t]
            if not np.all(np.isfinite(row)):
                continue
            d_p, s_mu = _compute_diversity_and_entropy(row, p)
            div_arr[t] = d_p
            ent_arr[t] = s_mu
            top1_arr[t] = float(np.max(row))

        rets = data.prices.pct_change().fillna(0.0).to_numpy(dtype=np.float64)
        if weights_history is not None:
            w_arr = (
                weights_history.reindex(index=idx, columns=assets)
                .fillna(0.0)
                .to_numpy(dtype=np.float64)
            )
        else:
            w_arr = np.where(np.isfinite(mu_arr), mu_arr, 1.0 / max(1, n_assets))

        excess_arr = np.full(t_len, np.nan, dtype=np.float64)
        for t in range(window, t_len):
            r_win = rets[t - window + 1 : t + 1]
            cov_t = np.cov(r_win, rowvar=False, ddof=1)
            if cov_t.ndim == 0:
                cov_t = np.array([[float(cov_t)]], dtype=np.float64)
            w_t = w_arr[t]
            if not np.all(np.isfinite(w_t)):
                continue
            diag_var = np.diag(cov_t)
            weighted_var = float(np.dot(w_t, diag_var))
            port_var = float(w_t @ cov_t @ w_t)
            gamma_star = 0.5 * (weighted_var - port_var) * float(annualization_factor)
            excess_arr[t] = max(0.0, gamma_star)

        return pd.DataFrame(
            {
                "diversity_p": div_arr,
                "shannon_entropy": ent_arr,
                "top1_concentration": top1_arr,
                "excess_growth_rate": excess_arr,
            },
            index=idx,
        )


__all__ = [
    "DiversityWeightedAllocator",
    "EntropyWeightedAllocator",
    "MarketDiversityDiagnostic",
    "RankBasedFGPAllocator",
]
