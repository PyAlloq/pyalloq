from typing import Any

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.interfaces import BaseCovarianceEstimator
from pyalloq_core.utils import (
    compute_clean_returns,
    nearest_psd,
    resolve_annualization_factor,
)


class RandomMatrixTheoryEstimator(BaseCovarianceEstimator):
    def __init__(
        self,
        denoise: bool = True,
        detone: bool = False,
        annualization_factor: float | None = None,
    ) -> None:
        self.denoise = denoise
        self.detone = detone
        self.annualization_factor = annualization_factor

    def estimate(self, data: MarketData, **kwargs: Any) -> pd.DataFrame:
        returns = compute_clean_returns(
            data.prices, warn_missing=True, context="RandomMatrixTheoryEstimator"
        )
        if len(returns) < 2:
            raise ValueError(
                "RandomMatrixTheoryEstimator requires at least 2 valid return observations."
            )
        scale = resolve_annualization_factor(returns, self.annualization_factor)
        T, N = returns.shape

        cov_empirical = returns.cov().to_numpy(dtype=np.float64) * scale
        if np.isnan(cov_empirical).any():
            cov_empirical = nearest_psd(cov_empirical)
        std_devs = np.sqrt(np.maximum(np.diag(cov_empirical), 1e-12))
        corr_matrix = returns.corr().fillna(0.0).to_numpy(dtype=np.float64, copy=True)
        np.fill_diagonal(corr_matrix, 1.0)

        evals, evecs = np.linalg.eigh(corr_matrix)

        indices = evals.argsort()[::-1]
        evals = evals[indices]
        evecs = evecs[:, indices]

        if self.denoise:
            q = T / N
            eMax = (1 + np.sqrt(1 / q)) ** 2

            n_factors = evals[evals > eMax].shape[0]

            if n_factors < N:
                noise_average = np.sum(evals[n_factors:]) / (N - n_factors)
                evals[n_factors:] = noise_average

        if self.detone:
            evals = evals[1:]
            evecs = evecs[:, 1:]

        corr_reconstructed = evecs @ np.diag(evals) @ evecs.T
        np.fill_diagonal(corr_reconstructed, 1.0)

        D = np.diag(std_devs)
        cov_reconstructed = D @ corr_reconstructed @ D

        cov_reconstructed = (cov_reconstructed + cov_reconstructed.T) / 2

        return pd.DataFrame(
            cov_reconstructed, index=data.prices.columns, columns=data.prices.columns
        )
