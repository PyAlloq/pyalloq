from __future__ import annotations

from typing import Any, Literal, cast

import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as sch
import scipy.spatial.distance as ssd
from pyalloq_core.data import MarketData
from pyalloq_core.interfaces import BaseAllocator
from pyalloq_core.results import OptimizationResult
from pyalloq_core.utils import cov_to_corr

from pyalloq.classical.optimizers.risk_parity import RiskParityAllocator

HERCRiskMeasure = Literal["variance", "std", "equal_risk_contribution"]


class HERCAllocator(BaseAllocator):
    """Hierarchical Equal Risk Contribution (HERC) portfolio allocator (Raffinot, 2019).

    Follows the published four-step HERC procedure:
      1. Hierarchical tree clustering on correlation distance ``d_ij = sqrt(0.5 * (1 - rho_ij))``.
      2. Optimal cluster count selection ``K*`` via the Gap Index (Tibshirani et al., 2001)
         unless ``n_clusters`` is specified explicitly.
      3. Top-down recursive allocation strictly along the dendrogram tree splits down to the
         ``K*`` flat clusters, weighting left/right subtrees inversely by cluster risk.
      4. Within-cluster allocation using Naive Risk Parity (inverse variance / inverse vol)
         or exact Equal Risk Contribution (ERC).
    """

    def __init__(
        self,
        tickers: list[str] | None = None,
        linkage_method: str = "ward",
        max_clusters: int = 10,
        n_clusters: int | None = None,
        risk_measure: HERCRiskMeasure = "variance",
        random_state: int | None = 42,
        n_gap_refs: int = 10,
    ) -> None:
        super().__init__(tickers or [])
        if risk_measure not in ("variance", "std", "equal_risk_contribution"):
            raise ValueError(
                f"Unknown risk_measure={risk_measure!r}. "
                "Expected 'variance', 'std', or 'equal_risk_contribution'."
            )
        self.linkage_method = linkage_method
        self.max_clusters = max(2, int(max_clusters))
        self.n_clusters = int(n_clusters) if n_clusters is not None else None
        self.risk_measure: HERCRiskMeasure = risk_measure
        self.random_state = random_state
        self.n_gap_refs = max(1, int(n_gap_refs))
        self.erc_solver = RiskParityAllocator(tickers)

    @staticmethod
    def _within_cluster_dispersion(dist: np.ndarray, labels: np.ndarray) -> float:
        total = 0.0
        for cid in np.unique(labels):
            idx = np.flatnonzero(labels == cid)
            if len(idx) > 1:
                sub = dist[np.ix_(idx, idx)]
                total += float(np.sum(sub**2)) / (2.0 * float(len(idx)))
        return total

    def _select_optimal_clusters(self, dist: np.ndarray, link: np.ndarray) -> int:
        n_assets = dist.shape[0]
        if self.n_clusters is not None:
            return int(np.clip(self.n_clusters, 1, n_assets))
        if n_assets <= 2:
            return n_assets

        k_max = min(n_assets, self.max_clusters)
        k_grid = list(range(1, k_max + 1))
        rng = np.random.default_rng(self.random_state)

        # Generate uniform reference distance matrices matching empirical scale
        upper_vals = dist[np.triu_indices(n_assets, k=1)]
        d_min = float(np.min(upper_vals)) if len(upper_vals) else 0.0
        d_max = float(np.max(upper_vals)) if len(upper_vals) else 1.0
        if d_max <= d_min + 1e-12:
            return 1

        ref_links: list[np.ndarray] = []
        ref_dists: list[np.ndarray] = []
        for _ in range(self.n_gap_refs):
            u = rng.uniform(d_min, d_max, size=len(upper_vals))
            r_mat = ssd.squareform(u)
            ref_dists.append(r_mat)
            ref_links.append(sch.linkage(u, method=cast(Any, self.linkage_method)))

        gaps = np.zeros(len(k_grid), dtype=np.float64)
        sds = np.zeros(len(k_grid), dtype=np.float64)
        for i, k in enumerate(k_grid):
            obs_labels = sch.fcluster(link, t=k, criterion="maxclust")
            wk = max(self._within_cluster_dispersion(dist, obs_labels), 1e-12)
            log_wk = float(np.log(wk))

            ref_logs = np.empty(self.n_gap_refs, dtype=np.float64)
            for b in range(self.n_gap_refs):
                r_labels = sch.fcluster(ref_links[b], t=k, criterion="maxclust")
                wkb = max(
                    self._within_cluster_dispersion(ref_dists[b], r_labels), 1e-12
                )
                ref_logs[b] = float(np.log(wkb))

            gaps[i] = float(np.mean(ref_logs)) - log_wk
            sd_k = float(np.std(ref_logs, ddof=1)) if self.n_gap_refs > 1 else 0.0
            sds[i] = sd_k * float(np.sqrt(1.0 + 1.0 / self.n_gap_refs))

        # Standard Tibshirani 1-SE rule: smallest k with gap[k] >= gap[k+1] - s[k+1]
        for i in range(len(k_grid) - 1):
            if gaps[i] >= gaps[i + 1] - sds[i + 1]:
                return (
                    max(2, k_grid[i]) if k_grid[i] == 1 and n_assets >= 2 else k_grid[i]
                )
        return k_grid[int(np.argmax(gaps))]

    def _naive_within_weights(self, cov: np.ndarray, cluster: list[int]) -> np.ndarray:
        k = len(cluster)
        if k == 1:
            return np.array([1.0], dtype=np.float64)
        sub_cov = cov[np.ix_(cluster, cluster)]
        if self.risk_measure == "equal_risk_contribution":
            df_sub = pd.DataFrame(sub_cov)
            erc_res = self.erc_solver.allocate(cov_matrix=df_sub)
            w = np.asarray(erc_res.weights.to_numpy(dtype=np.float64))
            if np.all(np.isfinite(w)) and float(np.sum(w)) > 1e-12:
                return np.maximum(w, 0.0) / float(np.sum(np.maximum(w, 0.0)))

        diag = np.maximum(np.diag(sub_cov).astype(np.float64), 1e-12)
        if self.risk_measure == "std":
            inv_r = 1.0 / np.sqrt(diag)
        else:
            inv_r = 1.0 / diag
        return inv_r / float(np.sum(inv_r))

    def _get_cluster_risk(self, cov: np.ndarray, cluster: list[int]) -> float:
        if len(cluster) == 1:
            val = float(max(cov[cluster[0], cluster[0]], 1e-12))
            return float(np.sqrt(val)) if self.risk_measure == "std" else val
        sub_cov = cov[np.ix_(cluster, cluster)]
        w = self._naive_within_weights(cov, cluster)
        var = float(max(w.T @ sub_cov @ w, 1e-12))
        return float(np.sqrt(var)) if self.risk_measure == "std" else var

    def allocate(
        self,
        data: MarketData | None = None,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        if cov_matrix is None and isinstance(data, pd.DataFrame):
            cov_matrix = data
            data = None
        if cov_matrix is None:
            raise ValueError("HERCAllocator requires cov_matrix")

        all_assets = list(cov_matrix.columns)
        diag_vals = np.diag(np.asarray(cov_matrix.values, dtype=np.float64))
        not_sentinel = (diag_vals > 0.0) & (diag_vals < 1e4)
        tradable_attr = cov_matrix.attrs.get("tradability_mask")
        if tradable_attr is not None:
            active_mask = np.asarray(tradable_attr, dtype=bool) & not_sentinel
        elif data is not None and len(data.prices) > 0:
            latest_p = data.prices.reindex(columns=all_assets).iloc[-1]
            active_mask = (
                latest_p.notna().to_numpy(dtype=bool)
                & np.isfinite(latest_p.to_numpy(dtype=np.float64))
                & not_sentinel
            )
        else:
            active_mask = not_sentinel

        if not np.all(active_mask) and np.any(active_mask):
            active_assets = [a for a, is_act in zip(all_assets, active_mask) if is_act]
            sub_cov = cov_matrix.loc[active_assets, active_assets].copy()
            sub_cov.attrs["tradability_mask"] = [True] * len(active_assets)
            sub_res = self.allocate(
                data=data,
                cov_matrix=sub_cov,
                expected_returns=expected_returns,
                **kwargs,
            )
            full_w = sub_res.weights.reindex(all_assets, fill_value=0.0)
            return OptimizationResult(
                weights=full_w,
                status=sub_res.status,
                metadata=sub_res.metadata,
            )

        cov_np = cov_matrix.to_numpy(dtype=np.float64)
        n_assets = len(all_assets)
        if n_assets == 0:
            raise ValueError("HERCAllocator requires at least one asset.")
        if n_assets == 1:
            return OptimizationResult(
                weights=pd.Series([1.0], index=cov_matrix.columns),
                status="OPTIMAL_HERC",
                metadata={
                    "optimal_n_clusters": 1,
                    "clusters": {str(all_assets[0]): "Cluster 1"},
                    "linkage_method": self.linkage_method,
                    "risk_measure": self.risk_measure,
                },
            )
        if n_assets == 2:
            w = self._naive_within_weights(cov_np, [0, 1])
            return OptimizationResult(
                weights=pd.Series(w, index=cov_matrix.columns),
                status="OPTIMAL_HERC",
                metadata={
                    "optimal_n_clusters": 2,
                    "clusters": {
                        str(all_assets[0]): "Cluster 1",
                        str(all_assets[1]): "Cluster 2",
                    },
                    "linkage_method": self.linkage_method,
                    "risk_measure": self.risk_measure,
                },
            )

        corr = cov_to_corr(cov_np)
        dist = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, 1.0))
        np.fill_diagonal(dist, 0.0)
        condensed_dist = ssd.squareform(dist, checks=False)
        link = sch.linkage(condensed_dist, method=cast(Any, self.linkage_method))

        k_opt = self._select_optimal_clusters(dist, link)
        cluster_labels = sch.fcluster(link, t=k_opt, criterion="maxclust")
        cluster_weights = {int(cid): 1.0 for cid in np.unique(cluster_labels)}

        # Top-down recursive allocation strictly along dendrogram tree splits
        root = sch.to_tree(link)
        leaves_cache: dict[int, list[int]] = {}

        def _get_leaves(node: sch.ClusterNode) -> list[int]:
            nid = node.get_id()
            if nid not in leaves_cache:
                leaves_cache[nid] = sorted(node.pre_order(lambda x: x.get_id()))
            return leaves_cache[nid]

        def _walk(node: sch.ClusterNode, weight_share: float) -> None:
            if node.is_leaf():
                cid = int(cluster_labels[node.get_id()])
                cluster_weights[cid] = weight_share
                return
            leaves = _get_leaves(node)
            cids = {int(cluster_labels[i]) for i in leaves}
            if len(cids) == 1:
                cluster_weights[next(iter(cids))] = weight_share
                return
            left_node = node.get_left()
            right_node = node.get_right()
            assert left_node is not None and right_node is not None
            left_leaves = _get_leaves(left_node)
            right_leaves = _get_leaves(right_node)
            risk_l = self._get_cluster_risk(cov_np, left_leaves)
            risk_r = self._get_cluster_risk(cov_np, right_leaves)
            denom = risk_l + risk_r
            alpha_l = (risk_r / denom) if denom > 1e-12 else 0.5
            _walk(left_node, weight_share * alpha_l)
            _walk(right_node, weight_share * (1.0 - alpha_l))

        _walk(root, 1.0)

        # Within-cluster Naive Risk Parity (or ERC)
        weights_arr = np.zeros(n_assets, dtype=np.float64)
        for cid, c_weight in cluster_weights.items():
            members = [int(i) for i in np.flatnonzero(cluster_labels == cid)]
            local_w = self._naive_within_weights(cov_np, members)
            weights_arr[members] = c_weight * local_w

        weights_arr = np.maximum(weights_arr, 0.0)
        w_sum = float(np.sum(weights_arr))
        if w_sum > 1e-12:
            weights_arr = weights_arr / w_sum

        cluster_map = {
            str(asset): f"Cluster {int(c)}"
            for asset, c in zip(cov_matrix.columns, cluster_labels)
        }
        return OptimizationResult(
            weights=pd.Series(weights_arr, index=cov_matrix.columns),
            status="OPTIMAL_HERC",
            metadata={
                "optimal_n_clusters": len(cluster_weights),
                "clusters": cluster_map,
                "linkage_method": self.linkage_method,
                "risk_measure": self.risk_measure,
                "linkage_matrix": link,
            },
        )
