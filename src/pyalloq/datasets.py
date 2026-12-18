"""Built-in offline sample datasets for tutorials, quickstarts, and demos."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData

_SAMPLE_ETFS: tuple[tuple[str, str, float, float], ...] = (
    ("SPY", "US Equities", 0.10, 0.16),
    ("QQQ", "US Tech", 0.13, 0.22),
    ("TLT", "Bonds", 0.03, 0.14),
    ("GLD", "Commodities", 0.06, 0.14),
    ("EFA", "Intl Equities", 0.07, 0.17),
    ("VNQ", "Real Estate", 0.06, 0.19),
)

_SAMPLE_CORR = np.array(
    [
        [1.00, 0.85, -0.25, 0.05, 0.78, 0.68],
        [0.85, 1.00, -0.20, 0.03, 0.70, 0.55],
        [-0.25, -0.20, 1.00, 0.22, -0.18, -0.05],
        [0.05, 0.03, 0.22, 1.00, 0.12, 0.08],
        [0.78, 0.70, -0.18, 0.12, 1.00, 0.60],
        [0.68, 0.55, -0.05, 0.08, 0.60, 1.00],
    ],
    dtype=np.float64,
)


def load_sample_etfs(n_days: int = 756, seed: int = 42) -> MarketData:
    """
    Generate a deterministic, offline 6-ETF multi-asset sample dataset.

    Includes US equities (``SPY``, ``QQQ``), long Treasuries (``TLT``),
    gold (``GLD``), international equities (``EFA``), and real estate (``VNQ``)
    along with sector metadata in ``data.cross_sectional``.

    Parameters
    ----------
    n_days:
        Number of business days to generate (default ``756``, ~3 trading years).
    seed:
        Random seed for reproducible synthetic price paths.
    """
    if n_days < 2:
        raise ValueError("n_days must be at least 2.")

    rng = np.random.default_rng(seed)
    tickers = [item[0] for item in _SAMPLE_ETFS]
    sectors = {item[0]: item[1] for item in _SAMPLE_ETFS}
    ann_mu = np.array([item[2] for item in _SAMPLE_ETFS], dtype=np.float64)
    ann_vol = np.array([item[3] for item in _SAMPLE_ETFS], dtype=np.float64)

    dt_step = 1.0 / 252.0
    daily_cov = np.outer(ann_vol, ann_vol) * _SAMPLE_CORR * dt_step
    chol = np.linalg.cholesky(daily_cov)

    daily_drift = (ann_mu - 0.5 * ann_vol**2) * dt_step
    z = rng.standard_normal((n_days, len(tickers)))
    log_rets = daily_drift + z @ chol.T
    log_rets[0, :] = 0.0

    prices_arr = 100.0 * np.exp(np.cumsum(log_rets, axis=0))
    dates = pd.bdate_range("2021-01-04", periods=n_days)
    prices = pd.DataFrame(prices_arr, index=dates, columns=tickers)

    return MarketData.from_prices(prices, sectors=sectors)


load_sample_data = load_sample_etfs

__all__ = ["load_sample_data", "load_sample_etfs"]
