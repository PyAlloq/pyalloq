"""Environment-invariant & partial-correlation feature governance selector."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureRole, FeatureScope

from pyalloq_features.core.base import BaseFeatureTransformer
from pyalloq_features.core.context import ComputeContext
from pyalloq_features.governance._common import (
    compute_purged_forward_returns,
    filter_market_data,
    resolve_candidate_keys,
    spearman_cs_ic,
)


def _residualize_against_confounders(
    feat_df: pd.DataFrame,
    confounders: Sequence[pd.DataFrame],
) -> pd.DataFrame:
    """Cross-sectionally OLS-residualize ``feat_df`` row-by-row against confounders."""
    if not confounders:
        return feat_df
    out = feat_df.to_numpy(dtype=np.float64).copy()
    conf_arrs = [
        c.reindex(index=feat_df.index, columns=feat_df.columns).to_numpy(
            dtype=np.float64
        )
        for c in confounders
    ]
    t_len, _n_assets = out.shape
    for t in range(t_len):
        y = out[t]
        cols = [np.ones_like(y)] + [c[t] for c in conf_arrs]
        x_mat = np.column_stack(cols)
        valid = np.isfinite(y) & np.all(np.isfinite(x_mat), axis=1)
        if int(np.sum(valid)) <= x_mat.shape[1] + 1:
            continue
        xv = x_mat[valid]
        yv = y[valid]
        beta, *_ = np.linalg.lstsq(xv, yv, rcond=None)
        out[t, valid] = yv - xv @ beta
    return pd.DataFrame(out, index=feat_df.index, columns=feat_df.columns)


def _partition_environments(
    data: MarketData,
    valid_len: int,
    *,
    n_environments: int,
    regime_feature_key: str | None,
) -> list[np.ndarray]:
    """Return index masks (length ``valid_len``) partitioning training rows into environments."""
    if valid_len <= 0:
        return []

    if regime_feature_key is not None and regime_feature_key in data.features:
        reg_df = data.features[regime_feature_key].iloc[:valid_len]
        if reg_df.shape[1] > 1:
            series = reg_df.mean(axis=1)
        else:
            series = reg_df.iloc[:, 0]
        vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
        finite = vals[np.isfinite(vals)]
        unique_vals = np.unique(finite)
        if 2 <= len(unique_vals) <= 8:
            envs = [np.where(vals == u)[0] for u in unique_vals]
            envs = [e for e in envs if len(e) >= 3]
            if len(envs) >= 2:
                return envs
        if len(finite) >= n_environments * 3:
            quantiles = np.linspace(0.0, 1.0, n_environments + 1)
            edges = np.quantile(finite, quantiles)
            edges[0] -= 1e-9
            edges[-1] += 1e-9
            envs = []
            for idx_e in range(n_environments):
                mask = (vals > edges[idx_e]) & (vals <= edges[idx_e + 1])
                pos = np.where(mask)[0]
                if len(pos) >= 3:
                    envs.append(pos)
            if len(envs) >= 2:
                return envs

    # Chronological blocks fallback
    k_envs = min(max(2, int(n_environments)), max(2, valid_len // 3))
    splits = np.array_split(np.arange(valid_len), k_envs)
    return [s for s in splits if len(s) >= 2]


class RegimeInvariantFeatureSelector(BaseFeatureTransformer):
    """Fold-fitted selector prioritizing features invariant across market regimes.

    Ranks candidate ``ASSET`` features by cross-environment Spearman Rank-IC
    stability:

        invariant_score_j = |E_e[IC_{j, e}]| - invariance_lambda * Std_e(IC_{j, e})

    with optional cross-sectional partial-correlation residualization against
    confounders (such as market volatility or style factors) and optional sign
    consistency filtering across regimes.
    """

    scope = FeatureScope.ASSET
    role = FeatureRole.ALPHA
    requires_fit = True

    def __init__(
        self,
        horizon: int = 5,
        *,
        purge_gap: int | None = None,
        n_environments: int = 3,
        regime_feature_key: str | None = None,
        confounder_keys: Sequence[str] = (),
        condition_on_market_vol: bool = True,
        vol_window: int = 20,
        invariance_lambda: float = 1.0,
        require_sign_consistency: bool = False,
        min_invariant_score: float = -np.inf,
        top_k: int | None = None,
        min_features: int = 1,
        candidate_keys: Sequence[str] | None = None,
        roles: Sequence[FeatureRole] | None = (FeatureRole.ALPHA,),
        exclude_keys: Sequence[str] = (),
        preserve_non_candidates: bool = True,
    ) -> None:
        self.horizon = max(1, int(horizon))
        self.purge_gap = purge_gap
        self.n_environments = max(2, int(n_environments))
        self.regime_feature_key = regime_feature_key
        self.confounder_keys = tuple(confounder_keys)
        self.condition_on_market_vol = bool(condition_on_market_vol)
        self.vol_window = max(3, int(vol_window))
        self.invariance_lambda = max(0.0, float(invariance_lambda))
        self.require_sign_consistency = bool(require_sign_consistency)
        self.min_invariant_score = float(min_invariant_score)
        self.top_k = int(top_k) if top_k is not None else None
        self.min_features = max(1, int(min_features))
        self.candidate_keys = (
            tuple(candidate_keys) if candidate_keys is not None else None
        )
        self.roles = tuple(roles) if roles is not None else None
        self.exclude_keys = tuple(exclude_keys)
        self.preserve_non_candidates = bool(preserve_non_candidates)

        self.is_fitted = False
        self.env_scores_: dict[str, dict[str, Any]] = {}
        self.selected_features_: list[str] = []
        self.dropped_features_: list[str] = []

    def fit(
        self,
        data: MarketData,
        *,
        context: ComputeContext | None = None,
    ) -> RegimeInvariantFeatureSelector:
        candidates = resolve_candidate_keys(
            data, self.candidate_keys, self.roles, self.exclude_keys
        )
        fwd_ret, valid_len = compute_purged_forward_returns(
            data.prices, horizon=self.horizon, purge_gap=self.purge_gap
        )
        env_indices = _partition_environments(
            data,
            valid_len,
            n_environments=self.n_environments,
            regime_feature_key=self.regime_feature_key,
        )

        confounders: list[pd.DataFrame] = []
        if valid_len >= 5:
            for c_key in self.confounder_keys:
                if c_key in data.features and c_key not in candidates:
                    confounders.append(data.features[c_key].iloc[:valid_len])
            if self.condition_on_market_vol:
                rets = data.prices.pct_change(fill_method=None)
                roll_vol = (
                    rets.rolling(self.vol_window, min_periods=2).std().iloc[:valid_len]
                )
                confounders.append(roll_vol)

        scores: dict[str, dict[str, Any]] = {}
        for k in candidates:
            if valid_len < 6 or not env_indices:
                scores[k] = {
                    "env_ics": [],
                    "mean_ic": 0.0,
                    "std_ic": 0.0,
                    "sign_consistent": True,
                    "invariant_score": 0.0,
                }
                continue

            feat_slice = data.features[k].iloc[:valid_len]
            feat_resid = _residualize_against_confounders(feat_slice, confounders)
            env_ics: list[float] = []
            for pos in env_indices:
                m_ic, _, _ = spearman_cs_ic(feat_resid.iloc[pos], fwd_ret.iloc[pos])
                env_ics.append(m_ic)

            ic_arr = np.asarray(env_ics, dtype=np.float64)
            mean_ic = float(np.mean(ic_arr))
            std_ic = float(np.std(ic_arr, ddof=1)) if len(ic_arr) > 1 else 0.0
            non_zero = ic_arr[np.abs(ic_arr) > 1e-8]
            sign_consistent = (
                bool(np.all(non_zero > 0.0) or np.all(non_zero < 0.0))
                if len(non_zero) > 0
                else True
            )
            inv_score = abs(mean_ic) - self.invariance_lambda * std_ic
            scores[k] = {
                "env_ics": env_ics,
                "mean_ic": mean_ic,
                "std_ic": std_ic,
                "sign_consistent": sign_consistent,
                "invariant_score": float(inv_score),
            }

        ranked = sorted(
            candidates,
            key=lambda k: (
                1 if scores[k]["sign_consistent"] else 0,
                scores[k]["invariant_score"],
            ),
            reverse=True,
        )

        selected: list[str] = []
        for k in ranked:
            s = scores[k]
            if self.require_sign_consistency and not s["sign_consistent"]:
                continue
            if s["invariant_score"] < self.min_invariant_score:
                continue
            selected.append(k)
            if self.top_k is not None and len(selected) >= self.top_k:
                break

        if len(selected) < self.min_features:
            for k in ranked:
                if k not in selected:
                    selected.append(k)
                if len(selected) >= min(self.min_features, len(ranked)):
                    break

        self.env_scores_ = scores
        self.selected_features_ = selected
        self.dropped_features_ = [k for k in candidates if k not in set(selected)]
        self.is_fitted = True
        return self

    def transform(self, data: MarketData) -> MarketData:
        if not self.is_fitted:
            raise RuntimeError(
                "RegimeInvariantFeatureSelector must be fit() before transform()."
            )
        return filter_market_data(data, self.dropped_features_)


__all__ = ["RegimeInvariantFeatureSelector"]
