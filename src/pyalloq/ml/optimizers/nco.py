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
        corr = cov_to_corr(cov_matrix.to_numpy())
        distance_matrix = np.sqrt(np.clip(0.5 * (1 - corr), 0.0, 1.0))

        kmeans = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=self.n_init,
        )
        clusters = kmeans.fit_predict(distance_matrix)

        final_weights = pd.Series(0.0, index=cov_matrix.columns)
        cluster_covariance = np.zeros((self.n_clusters, self.n_clusters))

        inner_weights_dict = {}
        for i in range(self.n_clusters):
            cluster_assets = cov_matrix.columns[clusters == i]
            sub_cov = cov_matrix.loc[cluster_assets, cluster_assets]

            inner_result = self.inner_optimizer.allocate(data=data, cov_matrix=sub_cov)
            inner_weights_dict[i] = inner_result.weights

            cluster_covariance[i, i] = (
                inner_result.weights.T @ sub_cov @ inner_result.weights
            )

        outer_cov_df = pd.DataFrame(cluster_covariance)
        outer_result = self.outer_optimizer.allocate(data=data, cov_matrix=outer_cov_df)

        for i in range(self.n_clusters):
            cluster_assets = cov_matrix.columns[clusters == i]
            final_weights[cluster_assets] = (
                inner_weights_dict[i] * outer_result.weights.iloc[i]
            )

        cluster_map = {
            str(asset): f"Cluster {int(c) + 1}"
            for asset, c in zip(cov_matrix.columns, clusters)
        }

        return OptimizationResult(
            weights=final_weights,
            status="OPTIMAL_NCO",
            metadata={
                "clusters": cluster_map,
                "cluster_labels": clusters.tolist(),
                "outer_weights": outer_result.weights.to_dict(),
                "random_state": self.random_state,
                "n_init": self.n_init,
            },
        )
