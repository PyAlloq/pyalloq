from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.enums import ObjectiveFunction
from pyalloq_core.interfaces import BaseAllocator
from pyalloq_core.results import OptimizationResult
from pyalloq_core.utils import cov_to_corr
from sklearn.cluster import KMeans

from pyalloq.classical.optimizers.markowitz import MarkowitzAllocator


class NCOAllocator(BaseAllocator):
    """Nested Clustered Optimization (NCO) portfolio allocator.

    Groups assets via ``KMeans`` on the correlation distance matrix, solves an
    inner optimization problem within each cluster, and combines the resulting
    cluster portfolios via an outer optimization step.

    Parameters
    ----------
    tickers : list[str] | None, default=None
        Optional list of asset tickers.
    inner_optimizer : BaseAllocator | None, default=None
        Optimizer applied within each cluster (defaults to ``MarkowitzAllocator``).
    outer_optimizer : BaseAllocator | None, default=None
        Optimizer applied across clusters (defaults to ``MarkowitzAllocator``).
    n_clusters : int, default=4
        Number of asset clusters for ``KMeans``.
    objective : ObjectiveFunction, default=ObjectiveFunction.MIN_VOLATILITY
        Objective used when constructing default inner/outer optimizers.
    random_state : int | None, default=42
        Random seed passed to ``KMeans`` for deterministic cluster assignments.
    n_init : int | Literal["auto"], default=10
        Number of ``KMeans`` centroid initializations.
    """

    def __init__(
        self,
        tickers: list[str] | None = None,
        inner_optimizer: BaseAllocator | None = None,
        outer_optimizer: BaseAllocator | None = None,
        n_clusters: int = 4,
        objective: ObjectiveFunction = ObjectiveFunction.MIN_VOLATILITY,
        random_state: int | None = 42,
        n_init: int | Literal["auto"] = 10,
    ) -> None:
        super().__init__(tickers=tickers or [])
        self.inner_optimizer = inner_optimizer or MarkowitzAllocator(
            self.tickers, objective
        )
        self.outer_optimizer = outer_optimizer or MarkowitzAllocator(
            self.tickers, objective
        )
        self.n_clusters = n_clusters
        self.objective = objective
        self.random_state = random_state
        self.n_init: int | Literal["auto"] = n_init

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        if cov_matrix is None:
            if data is None or data.prices is None or data.prices.empty:
                raise ValueError("NCOAllocator requires cov_matrix provided")
            _, cov_matrix = self._prepare_inputs(data.prices)
        n_assets = len(cov_matrix.columns)
        if n_assets == 0:
            raise ValueError("NCOAllocator requires at least one asset in cov_matrix.")
        if n_assets == 1:
            return OptimizationResult(
                weights=pd.Series([1.0], index=cov_matrix.columns),
                status="OPTIMAL_NCO",
                metadata={
                    "clusters": {str(cov_matrix.columns[0]): "Cluster 1"},
                    "cluster_labels": [0],
                    "outer_weights": {0: 1.0},
                    "effective_n_clusters": 1,
                    "random_state": self.random_state,
                    "n_init": self.n_init,
                },
            )

        eff_clusters = min(max(1, int(self.n_clusters)), n_assets)
        if eff_clusters == 1:
            inner_only = self.inner_optimizer.allocate(data=data, cov_matrix=cov_matrix)
            return OptimizationResult(
                weights=inner_only.weights.reindex(cov_matrix.columns, fill_value=0.0),
                status=inner_only.status,
                metadata={
                    "clusters": {str(a): "Cluster 1" for a in cov_matrix.columns},
                    "cluster_labels": [0] * n_assets,
                    "outer_weights": {0: 1.0},
                    "effective_n_clusters": 1,
                    "random_state": self.random_state,
                    "n_init": self.n_init,
                },
            )

        corr = cov_to_corr(cov_matrix.to_numpy())
        distance_matrix = np.sqrt(np.clip(0.5 * (1 - corr), 0.0, 1.0))

        kmeans = KMeans(
            n_clusters=eff_clusters,
            random_state=self.random_state,
            n_init=self.n_init,
        )
        clusters = kmeans.fit_predict(distance_matrix)

        unique_clusters = sorted(int(c) for c in np.unique(clusters))
        k_actual = len(unique_clusters)
        final_weights = pd.Series(0.0, index=cov_matrix.columns)
        cluster_covariance = np.zeros((k_actual, k_actual), dtype=np.float64)

        inner_weights_dict: dict[int, pd.Series] = {}
        cluster_assets_dict: dict[int, pd.Index] = {}
        for pos, cid in enumerate(unique_clusters):
            cluster_assets = cov_matrix.columns[clusters == cid]
            cluster_assets_dict[pos] = cluster_assets
            if len(cluster_assets) == 1:
                inner_w = pd.Series([1.0], index=cluster_assets)
            else:
                sub_cov = cov_matrix.loc[cluster_assets, cluster_assets]
                inner_result = self.inner_optimizer.allocate(
                    data=data, cov_matrix=sub_cov
                )
                inner_w = inner_result.weights.reindex(cluster_assets, fill_value=0.0)
            inner_weights_dict[pos] = inner_w

        for pos_i in range(k_actual):
            assets_i = cluster_assets_dict[pos_i]
            w_i = inner_weights_dict[pos_i].to_numpy(dtype=np.float64)
            for pos_j in range(pos_i, k_actual):
                assets_j = cluster_assets_dict[pos_j]
                w_j = inner_weights_dict[pos_j].to_numpy(dtype=np.float64)
                cov_ij = cov_matrix.loc[assets_i, assets_j].to_numpy(dtype=np.float64)
                val = float(w_i.T @ cov_ij @ w_j)
                cluster_covariance[pos_i, pos_j] = val
                cluster_covariance[pos_j, pos_i] = val

        if k_actual == 1:
            outer_w = pd.Series([1.0], index=[0])
        else:
            outer_cov_df = pd.DataFrame(cluster_covariance)
            outer_result = self.outer_optimizer.allocate(
                data=data, cov_matrix=outer_cov_df
            )
            outer_w = outer_result.weights

        for pos in range(k_actual):
            cluster_assets = cluster_assets_dict[pos]
            final_weights[cluster_assets] = inner_weights_dict[pos] * float(
                outer_w.iloc[pos]
            )

        remap = {cid: pos for pos, cid in enumerate(unique_clusters)}
        cluster_map = {
            str(asset): f"Cluster {remap[int(c)] + 1}"
            for asset, c in zip(cov_matrix.columns, clusters)
        }

        return OptimizationResult(
            weights=final_weights,
            status="OPTIMAL_NCO",
            metadata={
                "clusters": cluster_map,
                "cluster_labels": clusters.tolist(),
                "outer_weights": outer_w.to_dict(),
                "effective_n_clusters": k_actual,
                "random_state": self.random_state,
                "n_init": self.n_init,
            },
        )
