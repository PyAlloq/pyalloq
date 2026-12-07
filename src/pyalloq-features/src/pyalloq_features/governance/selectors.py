"""Causal feature selection transformers: RollingRankICSelector & ClusteredMDASelector."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureRole, FeatureScope
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.linear_model import Ridge

from pyalloq_features.core.base import BaseFeatureTransformer
from pyalloq_features.core.context import ComputeContext
from pyalloq_features.governance._common import (
    compute_purged_forward_returns,
    filter_market_data,
    resolve_candidate_keys,
    spearman_cs_ic,
)


class RollingRankICSelector(BaseFeatureTransformer):
    """Causal fold-fitted feature selector filtering by purged cross-sectional Rank-IC."""

    scope = FeatureScope.ASSET
    role = FeatureRole.ALPHA
    requires_fit = True

    def __init__(
        self,
        horizon: int = 5,
        *,
        purge_gap: int | None = None,
        min_abs_ic: float = 0.0,
        min_ic_ir: float | None = None,
        top_k: int | None = None,
        min_features: int = 1,
        candidate_keys: Sequence[str] | None = None,
        roles: Sequence[FeatureRole] | None = (FeatureRole.ALPHA,),
        exclude_keys: Sequence[str] = (),
        preserve_non_candidates: bool = True,
    ) -> None:
        self.horizon = max(1, int(horizon))
        self.purge_gap = purge_gap
        self.min_abs_ic = max(0.0, float(min_abs_ic))
        self.min_ic_ir = float(min_ic_ir) if min_ic_ir is not None else None
        self.top_k = int(top_k) if top_k is not None else None
        self.min_features = max(1, int(min_features))
        self.candidate_keys = (
            tuple(candidate_keys) if candidate_keys is not None else None
        )
        self.roles = tuple(roles) if roles is not None else None
        self.exclude_keys = tuple(exclude_keys)
        self.preserve_non_candidates = bool(preserve_non_candidates)

        self.is_fitted = False
        self.ic_scores_: dict[str, dict[str, float]] = {}
        self.selected_features_: list[str] = []
        self.dropped_features_: list[str] = []

    def fit(
        self,
        data: MarketData,
        *,
        context: ComputeContext | None = None,
    ) -> RollingRankICSelector:
        candidates = resolve_candidate_keys(
            data, self.candidate_keys, self.roles, self.exclude_keys
        )
        fwd_ret, valid_len = compute_purged_forward_returns(
            data.prices, horizon=self.horizon, purge_gap=self.purge_gap
        )

        scores: dict[str, dict[str, float]] = {}
        for k in candidates:
            if valid_len < 3:
                scores[k] = {"mean_ic": 0.0, "std_ic": 0.0, "ic_ir": 0.0}
            else:
                feat_slice = data.features[k].iloc[:valid_len]
                m_ic, s_ic, ir = spearman_cs_ic(feat_slice, fwd_ret)
                scores[k] = {"mean_ic": m_ic, "std_ic": s_ic, "ic_ir": ir}

        ranked = sorted(
            candidates,
            key=lambda k: (abs(scores[k]["ic_ir"]), abs(scores[k]["mean_ic"])),
            reverse=True,
        )

        passed: list[str] = []
        for k in ranked:
            m_ic = abs(scores[k]["mean_ic"])
            ir = abs(scores[k]["ic_ir"])
            if m_ic < self.min_abs_ic:
                continue
            if self.min_ic_ir is not None and ir < self.min_ic_ir:
                continue
            passed.append(k)

        if not passed and ranked:
            passed = ranked[: min(self.min_features, len(ranked))]
        elif len(passed) < self.min_features and len(ranked) >= self.min_features:
            for k in ranked:
                if k not in passed:
                    passed.append(k)
                if len(passed) >= self.min_features:
                    break

        if self.top_k is not None:
            passed = passed[: max(1, self.top_k)]

        passed_set = set(passed)
        self.ic_scores_ = scores
        self.selected_features_ = passed
        if self.preserve_non_candidates:
            self.dropped_features_ = [k for k in candidates if k not in passed_set]
        else:
            self.dropped_features_ = [k for k in data.features if k not in passed_set]
        self.is_fitted = True
        return self

    def transform(self, data: MarketData) -> MarketData:
        self._check_is_fitted()
        return filter_market_data(data, self.dropped_features_)


class ClusteredMDASelector(BaseFeatureTransformer):
    """de Prado Clustered Mean Decrease Accuracy (MDA) feature selector.

    Groups collinear features via hierarchical correlation clustering before
    running purged temporal CV permutation importance so correlated indicators
    never dilute each other's importance (substitution-effect mitigation).
    """

    scope = FeatureScope.ASSET
    role = FeatureRole.ALPHA
    requires_fit = True

    def __init__(
        self,
        horizon: int = 5,
        *,
        purge_gap: int | None = None,
        corr_threshold: float = 0.70,
        max_clusters: int | None = None,
        n_splits: int = 3,
        n_repeats: int = 3,
        top_k_clusters: int | None = None,
        min_mda: float = -np.inf,
        select_per_cluster: Literal["all", "best"] = "all",
        candidate_keys: Sequence[str] | None = None,
        roles: Sequence[FeatureRole] | None = (FeatureRole.ALPHA,),
        exclude_keys: Sequence[str] = (),
        preserve_non_candidates: bool = True,
        random_state: int = 42,
    ) -> None:
        self.horizon = max(1, int(horizon))
        self.purge_gap = purge_gap
        self.corr_threshold = float(np.clip(corr_threshold, 0.05, 0.99))
        self.max_clusters = int(max_clusters) if max_clusters is not None else None
        self.n_splits = max(2, int(n_splits))
        self.n_repeats = max(1, int(n_repeats))
        self.top_k_clusters = (
            int(top_k_clusters) if top_k_clusters is not None else None
        )
        self.min_mda = float(min_mda)
        self.select_per_cluster: Literal["all", "best"] = select_per_cluster
        self.candidate_keys = (
            tuple(candidate_keys) if candidate_keys is not None else None
        )
        self.roles = tuple(roles) if roles is not None else None
        self.exclude_keys = tuple(exclude_keys)
        self.preserve_non_candidates = bool(preserve_non_candidates)
        self.random_state = int(random_state)

        self.is_fitted = False
        self.clusters_: dict[int, list[str]] = {}
        self.cluster_mda_: dict[int, float] = {}
        self.selected_features_: list[str] = []
        self.dropped_features_: list[str] = []

    def fit(
        self,
        data: MarketData,
        *,
        context: ComputeContext | None = None,
    ) -> ClusteredMDASelector:
        candidates = resolve_candidate_keys(
            data, self.candidate_keys, self.roles, self.exclude_keys
        )
        if len(candidates) <= 1:
            self.clusters_ = {1: list(candidates)} if candidates else {}
            self.cluster_mda_ = {1: 0.0} if candidates else {}
            self.selected_features_ = list(candidates)
            self.dropped_features_ = []
            self.is_fitted = True
            return self

        fwd_ret, valid_len = compute_purged_forward_returns(
            data.prices, horizon=self.horizon, purge_gap=self.purge_gap
        )
        if valid_len < 6:
            self.clusters_ = {1: list(candidates)}
            self.cluster_mda_ = {1: 0.0}
            self.selected_features_ = list(candidates)
            self.dropped_features_ = []
            self.is_fitted = True
            return self

        assets = list(data.prices.columns)
        idx = fwd_ret.index
        d_feat = len(candidates)

        # Build panel (T_valid * N, D) + y (T_valid * N,) + time indices
        feat_cubes = [
            data.features[k]
            .reindex(index=idx, columns=assets)
            .to_numpy(dtype=np.float64)
            for k in candidates
        ]
        x_3d = np.stack(feat_cubes, axis=-1)  # (T_valid, N, D)
        y_2d = fwd_ret.reindex(index=idx, columns=assets).to_numpy(dtype=np.float64)

        t_grid = np.repeat(
            np.arange(valid_len, dtype=np.int64)[:, None], len(assets), axis=1
        )
        x_flat = x_3d.reshape(-1, d_feat)
        y_flat = y_2d.reshape(-1)
        t_flat = t_grid.reshape(-1)

        valid_mask = np.isfinite(y_flat) & np.all(np.isfinite(x_flat), axis=1)
        if int(np.sum(valid_mask)) < 12:
            # Fallback to partial-finite rows filled with 0.0
            valid_mask = np.isfinite(y_flat)
            x_flat = np.nan_to_num(x_flat, nan=0.0, posinf=0.0, neginf=0.0)
        x_use = x_flat[valid_mask]
        y_use = y_flat[valid_mask]
        t_use = t_flat[valid_mask]

        if len(y_use) < 8:
            self.clusters_ = {1: list(candidates)}
            self.cluster_mda_ = {1: 0.0}
            self.selected_features_ = list(candidates)
            self.dropped_features_ = []
            self.is_fitted = True
            return self

        # Standardize X and y
        x_mean = np.mean(x_use, axis=0)
        x_std = np.std(x_use, axis=0)
        x_std = np.where(x_std > 1e-8, x_std, 1.0)
        x_z = (x_use - x_mean) / x_std

        y_std = float(np.std(y_use))
        y_z = (y_use - float(np.mean(y_use))) / (y_std if y_std > 1e-8 else 1.0)

        # Correlation clustering across features
        corr = np.corrcoef(x_z, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        corr = 0.5 * (corr + corr.T)
        np.fill_diagonal(corr, 1.0)
        dist_mat = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, 1.0))
        np.fill_diagonal(dist_mat, 0.0)

        condensed = squareform(dist_mat, checks=False)
        z_link = linkage(condensed, method="average")
        if self.max_clusters is not None:
            labels = fcluster(z_link, t=max(1, self.max_clusters), criterion="maxclust")
        else:
            dist_thresh = float(np.sqrt(0.5 * (1.0 - self.corr_threshold)))
            labels = fcluster(z_link, t=dist_thresh, criterion="distance")

        clusters: dict[int, list[int]] = {}
        clusters_named: dict[int, list[str]] = {}
        for col_idx, lbl in enumerate(labels):
            cid = int(lbl)
            clusters.setdefault(cid, []).append(col_idx)
            clusters_named.setdefault(cid, []).append(candidates[col_idx])

        # Purged temporal CV folds over unique time indices
        unique_t = np.unique(t_use)
        n_folds = min(self.n_splits, max(2, len(unique_t) // 3))
        fold_bins = np.array_split(unique_t, n_folds)
        purge = self.horizon if self.purge_gap is None else max(0, int(self.purge_gap))
        rng = np.random.default_rng(self.random_state)

        mda_accum: dict[int, list[float]] = {cid: [] for cid in clusters}
        for test_t in fold_bins:
            if len(test_t) == 0:
                continue
            t_min = int(test_t[0])
            t_max = int(test_t[-1])
            test_mask = (t_use >= t_min) & (t_use <= t_max)
            train_mask = (t_use < (t_min - purge)) | (t_use > (t_max + purge))
            if int(np.sum(train_mask)) < 6 or int(np.sum(test_mask)) < 3:
                continue

            model = Ridge(alpha=1.0)
            model.fit(x_z[train_mask], y_z[train_mask])
            x_te = x_z[test_mask]
            y_te = y_z[test_mask]
            base_pred = model.predict(x_te)
            base_score = -float(np.mean((y_te - base_pred) ** 2))

            for cid, col_idxs in clusters.items():
                perm_scores: list[float] = []
                for _ in range(self.n_repeats):
                    x_perm = x_te.copy()
                    perm_order = rng.permutation(len(x_te))
                    x_perm[:, col_idxs] = x_te[perm_order][:, col_idxs]
                    pred_p = model.predict(x_perm)
                    perm_scores.append(-float(np.mean((y_te - pred_p) ** 2)))
                mda_accum[cid].append(base_score - float(np.mean(perm_scores)))

        cluster_mda: dict[int, float] = {
            cid: float(np.mean(vals)) if vals else 0.0
            for cid, vals in mda_accum.items()
        }
        sorted_cids = sorted(
            clusters.keys(), key=lambda c: cluster_mda[c], reverse=True
        )
        chosen_cids = [c for c in sorted_cids if cluster_mda[c] >= self.min_mda]
        if not chosen_cids:
            chosen_cids = [sorted_cids[0]]
        if self.top_k_clusters is not None:
            chosen_cids = chosen_cids[: max(1, self.top_k_clusters)]

        selected: list[str] = []
        if self.select_per_cluster == "best":
            ic_map = {
                k: abs(spearman_cs_ic(data.features[k].iloc[:valid_len], fwd_ret)[0])
                for k in candidates
            }
            for cid in chosen_cids:
                best_k = max(clusters_named[cid], key=lambda k: ic_map.get(k, 0.0))
                selected.append(best_k)
        else:
            for cid in chosen_cids:
                selected.extend(clusters_named[cid])

        selected_set = set(selected)
        # Preserve original registration order
        selected_ordered = [k for k in candidates if k in selected_set]

        self.clusters_ = clusters_named
        self.cluster_mda_ = cluster_mda
        self.selected_features_ = selected_ordered
        if self.preserve_non_candidates:
            self.dropped_features_ = [k for k in candidates if k not in selected_set]
        else:
            self.dropped_features_ = [k for k in data.features if k not in selected_set]
        self.is_fitted = True
        return self

    def transform(self, data: MarketData) -> MarketData:
        self._check_is_fitted()
        return filter_market_data(data, self.dropped_features_)


__all__ = ["ClusteredMDASelector", "RollingRankICSelector"]
