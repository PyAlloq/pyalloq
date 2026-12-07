"""Redundancy pruning transformer (variance, NaN coverage, pairwise corr, VIF)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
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


class RedundancyPruner(BaseFeatureTransformer):
    """Fold-fitted redundancy pruner removing degenerate, collinear, and high-VIF features."""

    scope = FeatureScope.ASSET
    role = FeatureRole.ALPHA
    requires_fit = True

    def __init__(
        self,
        max_corr: float = 0.90,
        *,
        min_variance: float = 1e-10,
        max_nan_fraction: float = 0.50,
        max_vif: float | None = None,
        rank_by_ic: bool = False,
        horizon: int = 5,
        candidate_keys: Sequence[str] | None = None,
        roles: Sequence[FeatureRole] | None = (FeatureRole.ALPHA,),
        exclude_keys: Sequence[str] = (),
        preserve_non_candidates: bool = True,
    ) -> None:
        self.max_corr = float(np.clip(max_corr, 0.1, 0.9999))
        self.min_variance = max(0.0, float(min_variance))
        self.max_nan_fraction = float(np.clip(max_nan_fraction, 0.0, 1.0))
        self.max_vif = float(max_vif) if max_vif is not None else None
        self.rank_by_ic = bool(rank_by_ic)
        self.horizon = max(1, int(horizon))
        self.candidate_keys = (
            tuple(candidate_keys) if candidate_keys is not None else None
        )
        self.roles = tuple(roles) if roles is not None else None
        self.exclude_keys = tuple(exclude_keys)
        self.preserve_non_candidates = bool(preserve_non_candidates)

        self.is_fitted = False
        self.selected_features_: list[str] = []
        self.dropped_features_: dict[str, str] = {}

    def fit(
        self,
        data: MarketData,
        *,
        context: ComputeContext | None = None,
    ) -> RedundancyPruner:
        candidates = resolve_candidate_keys(
            data, self.candidate_keys, self.roles, self.exclude_keys
        )
        if not candidates:
            self.selected_features_ = []
            self.dropped_features_ = {}
            self.is_fitted = True
            return self

        dropped: dict[str, str] = {}
        surviving: list[str] = []
        flat_vecs: dict[str, np.ndarray] = {}
        assets = list(data.prices.columns)
        idx = data.prices.index

        for k in candidates:
            arr = (
                data.features[k]
                .reindex(index=idx, columns=assets)
                .to_numpy(dtype=np.float64)
                .reshape(-1)
            )
            nan_frac = float(np.mean(~np.isfinite(arr))) if len(arr) > 0 else 1.0
            if nan_frac > self.max_nan_fraction:
                dropped[k] = f"nan_fraction={nan_frac:.3f}>{self.max_nan_fraction}"
                continue
            finite_vals = arr[np.isfinite(arr)]
            var_val = float(np.var(finite_vals)) if len(finite_vals) > 1 else 0.0
            if var_val < self.min_variance:
                dropped[k] = f"variance={var_val:.3e}<{self.min_variance}"
                continue
            surviving.append(k)
            flat_vecs[k] = arr

        if not surviving:
            # Always preserve at least the first candidate if all failed thresholds
            surviving = [candidates[0]]
            dropped.pop(candidates[0], None)
            flat_vecs[candidates[0]] = (
                data.features[candidates[0]]
                .reindex(index=idx, columns=assets)
                .to_numpy(dtype=np.float64)
                .reshape(-1)
            )

        if self.rank_by_ic and len(surviving) > 1:
            fwd_ret, valid_len = compute_purged_forward_returns(
                data.prices, horizon=self.horizon
            )
            if valid_len >= 3:
                surviving = sorted(
                    surviving,
                    key=lambda k: abs(
                        spearman_cs_ic(data.features[k].iloc[:valid_len], fwd_ret)[0]
                    ),
                    reverse=True,
                )

        # Pairwise correlation deduplication
        kept: list[str] = []
        kept_z: list[np.ndarray] = []
        for k in surviving:
            vec = flat_vecs[k]
            vec_filled = np.where(
                np.isfinite(vec),
                vec,
                float(np.nanmean(vec)) if np.any(np.isfinite(vec)) else 0.0,
            )
            sd = float(np.std(vec_filled))
            z = (vec_filled - float(np.mean(vec_filled))) / (sd if sd > 1e-12 else 1.0)
            is_dup = False
            for prev_k, prev_z in zip(kept, kept_z, strict=True):
                corr = abs(float(np.dot(z, prev_z) / max(1, len(z))))
                if corr > self.max_corr:
                    dropped[k] = f"corr({k},{prev_k})={corr:.3f}>{self.max_corr}"
                    is_dup = True
                    break
            if not is_dup:
                kept.append(k)
                kept_z.append(z)

        # Iterative VIF pruning if requested
        if self.max_vif is not None and len(kept) >= 2:
            z_mat = np.column_stack(kept_z)
            while len(kept) >= 2:
                corr_mat = (z_mat.T @ z_mat) / float(max(1, z_mat.shape[0]))
                corr_mat = 0.5 * (corr_mat + corr_mat.T)
                np.fill_diagonal(corr_mat, 1.0)
                inv_corr = np.linalg.pinv(
                    corr_mat + 1e-8 * np.eye(len(kept), dtype=np.float64)
                )
                vifs = np.diag(inv_corr)
                worst_idx = int(np.argmax(vifs))
                worst_vif = float(vifs[worst_idx])
                if worst_vif <= self.max_vif:
                    break
                dropped_k = kept.pop(worst_idx)
                dropped[dropped_k] = f"vif={worst_vif:.2f}>{self.max_vif}"
                z_mat = np.delete(z_mat, worst_idx, axis=1)

        kept_set = set(kept)
        self.selected_features_ = [k for k in candidates if k in kept_set]
        if not self.preserve_non_candidates:
            for k in data.features:
                if k not in kept_set and k not in dropped:
                    dropped[k] = "non_candidate_dropped"
        self.dropped_features_ = dropped
        self.is_fitted = True
        return self

    def transform(self, data: MarketData) -> MarketData:
        self._check_is_fitted()
        return filter_market_data(data, list(self.dropped_features_.keys()))


__all__ = ["RedundancyPruner"]
