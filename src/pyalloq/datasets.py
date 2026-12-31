"""Built-in offline sample datasets for tutorials, quickstarts, and demos."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_data_connector.ken_french import (
    FactorModel,
    FrenchFreq,
    IndustryCount,
    IndustryWeighting,
    KenFrenchClient,
)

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
    Generate a deterministic, offline simulated 6-ETF multi-asset sample dataset.

    Produces synthetic correlated price paths labeled with real ETF tickers
    (US equities ``SPY``, ``QQQ``; long Treasuries ``TLT``; gold ``GLD``;
    international equities ``EFA``; and real estate ``VNQ``) along with sector
    metadata in ``data.cross_sectional``. For offline demos only — not actual
    historical market prices.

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
    prices.attrs["is_simulated"] = True
    prices.attrs["data_source_notice"] = (
        "SIMULATED DATA — Synthetic correlated price paths labeled with real ETF tickers "
        "(SPY, QQQ, TLT, GLD, EFA, VNQ) for offline demonstration only. "
        "Not actual historical market prices."
    )

    return MarketData.from_prices(prices, sectors=sectors)


load_sample_data = load_sample_etfs


def load_fama_french_industries(
    n_industries: IndustryCount = 10,
    *,
    freq: FrenchFreq = "daily",
    weighting: IndustryWeighting = "value",
    start: str | dt.date | dt.datetime | None = None,
    end: str | dt.date | dt.datetime | None = None,
    factors: FactorModel | None = "ff5",
    dropna_assets: bool = True,
    cache_dir: str | Path | None = None,
    force_refresh: bool = False,
) -> MarketData:
    """
    Fetch Kenneth French 10, 30, or 49 Industry Portfolios on demand as ``MarketData``.

    Downloads the public zip archive on first use and caches it locally under
    ``~/.cache/pyalloq/ken_french`` (zero bundled data in the package wheel).
    Prepends a base-100 anchor price row one period before ``start`` so that
    ``MarketData.get_returns()`` preserves the first period's return.
    When ``factors`` is ``"ff3"`` or ``"ff5"``, attaches annualized ``RF`` to
    ``MarketData.risk_free_rate`` and factor returns to ``MarketData.features``.
    """
    client = KenFrenchClient(cache_dir=cache_dir)
    return client.get_industry_market_data(
        n_industries=n_industries,
        freq=freq,
        weighting=weighting,
        start=start,
        end=end,
        factors=factors,
        dropna_assets=dropna_assets,
        force_refresh=force_refresh,
    )


def load_fama_french_factors(
    model: FactorModel = "ff5",
    *,
    freq: FrenchFreq = "daily",
    start: str | dt.date | dt.datetime | None = None,
    end: str | dt.date | dt.datetime | None = None,
    cache_dir: str | Path | None = None,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Fetch Fama-French 3-factor (``"ff3"``) or 5-factor (``"ff5"``) returns plus ``RF``
    on demand as a decimal periodic returns DataFrame.
    """
    client = KenFrenchClient(cache_dir=cache_dir)
    return client.get_factors(
        model=model,
        freq=freq,
        start=start,
        end=end,
        force_refresh=force_refresh,
    )


__all__ = [
    "load_fama_french_factors",
    "load_fama_french_industries",
    "load_sample_data",
    "load_sample_etfs",
]
