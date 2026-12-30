import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
from typing import Generator
from pyalloq_core.data import MarketData


class BaseWindowSplitter(ABC):
    @abstractmethod
    def split(
        self,
        data: MarketData,
        rebalance_dates: pd.DatetimeIndex,
    ) -> Generator[tuple[pd.Timestamp, MarketData], None, None]:
        """Yields (current date, sliced_market_data)"""
        pass


class RollingWindowSplitter(BaseWindowSplitter):
    """Yield rolling windows of ``lookback_window`` price observations (rows).

    Note: ``lookback_window`` counts price rows rather than returns, so
    ``lookback_window=120`` provides ``119`` periodic returns to estimators.
    Pass ``121`` when exactly ``120`` returns are required.
    """

    def __init__(self, lookback_window: int = 252, horizon_steps: int = 0) -> None:
        self.lookback_window = lookback_window
        self.horizon_steps = horizon_steps

    def split(
        self,
        data: MarketData,
        rebalance_dates: pd.DatetimeIndex,
    ) -> Generator[tuple[pd.Timestamp, MarketData], None, None]:
        for current_date in rebalance_dates:
            data_window = data.slice_time(
                end_date=current_date,
                lookback=self.lookback_window,
                horizon_steps=self.horizon_steps,
            )

            if len(data_window.prices) >= self.lookback_window:
                yield current_date, data_window


class ExpandingWindowSplitter(BaseWindowSplitter):
    """Yield expanding windows containing at least ``min_periods`` price observations (rows).

    Note: ``min_periods`` counts price rows rather than returns, so
    ``min_periods=120`` provides at least ``119`` periodic returns.
    """

    def __init__(self, min_periods: int = 252, horizon_steps: int = 0) -> None:
        self.min_periods = min_periods
        self.horizon_steps = horizon_steps

    def split(
        self,
        data: MarketData,
        rebalance_dates: pd.DatetimeIndex,
    ) -> Generator[tuple[pd.Timestamp, MarketData], None, None]:
        for current_date in rebalance_dates:
            data_window = data.slice_time(
                end_date=current_date, lookback=None, horizon_steps=self.horizon_steps
            )

            if len(data_window.prices) >= self.min_periods:
                yield current_date, data_window


def _splice_noncontiguous_prices(
    prices: pd.DataFrame, keep_indices: np.ndarray
) -> pd.DataFrame:
    """Rebase non-contiguous price blocks so removed test intervals never leak across gaps.

    Preserves every intra-block return exactly, rebases each subsequent block per column
    so its first price matches the prior block's last valid price (zero cross-gap return),
    and records block-boundary timestamps in ``attrs['gap_boundary_dates']`` so return
    helpers drop those boundary rows cleanly.
    """
    idx_sorted = np.sort(np.asarray(keep_indices, dtype=int))
    if len(idx_sorted) == 0:
        return prices.iloc[idx_sorted].copy()

    breaks = np.where(np.diff(idx_sorted) > 1)[0] + 1
    if len(breaks) == 0:
        return prices.iloc[idx_sorted].copy()

    blocks = np.split(idx_sorted, breaks)
    rebased_parts: list[pd.DataFrame] = []
    boundary_dates: list[pd.Timestamp] = []

    prev_last_valid = pd.Series(np.nan, index=prices.columns, dtype=np.float64)
    for b_idx, blk_indices in enumerate(blocks):
        blk = prices.iloc[blk_indices].astype(np.float64).copy()
        if b_idx == 0:
            rebased_parts.append(blk)
        else:
            boundary_dates.append(pd.Timestamp(blk.index[0]))
            for col in blk.columns:
                prev_val = prev_last_valid[col]
                fv = blk[col].first_valid_index()
                if pd.notna(prev_val) and fv is not None:
                    curr_val = float(blk[col].loc[fv])  # type: ignore[arg-type]
                    if np.isfinite(curr_val) and curr_val > 0.0:
                        scale = float(prev_val) / curr_val
                        blk[col] = blk[col] * scale
            rebased_parts.append(blk)

        for col in blk.columns:
            lv = blk[col].last_valid_index()
            if lv is not None:
                val = float(blk[col].loc[lv])  # type: ignore[arg-type]
                if np.isfinite(val) and val > 0.0:
                    prev_last_valid[col] = np.float64(val)

    out = pd.concat(rebased_parts, axis=0)
    out.attrs = dict(prices.attrs)
    out.attrs["gap_boundary_dates"] = tuple(boundary_dates)
    return out


class PurgedKFoldSplitter:
    """
    Used strictly for Cross-Validation (Deep Learning / ML training).
    Splits data into K folds, applying a purge and embargo to prevent data leakage.
    """

    def __init__(self, n_splits: int = 5, embargo_pct: float = 0.01) -> None:
        self.n_splits = n_splits
        self.embargo_pct = embargo_pct

    def split(
        self, data: MarketData
    ) -> Generator[tuple[MarketData, MarketData], None, None]:
        """Yields (train_data, test_data) for neural network training."""

        total_length = len(data.prices)
        fold_size = total_length // self.n_splits
        embargo_size = int(total_length * self.embargo_pct)

        indices = np.arange(total_length)
        dates = data.prices.index

        for i in range(self.n_splits):
            test_start = i * fold_size
            test_end = test_start + fold_size if i < self.n_splits - 1 else total_length

            test_indices = indices[test_start:test_end]
            train_indices_left = indices[: max(0, test_start - embargo_size)]
            train_indices_right = indices[min(total_length, test_end + embargo_size) :]

            train_indices = np.concatenate([train_indices_left, train_indices_right])

            if len(train_indices) == 0:
                continue

            train_dates = dates[train_indices]
            test_dates = dates[test_indices]

            train_futures = {
                k: pd.concat(
                    [
                        v.reindex(train_dates).ffill().fillna(0.0),
                        v.loc[v.index > train_dates[-1]],
                    ]
                )
                for k, v in data.future_features.items()
            }
            test_futures = {
                k: pd.concat(
                    [
                        v.reindex(test_dates).ffill().fillna(0.0),
                        v.loc[v.index > test_dates[-1]],
                    ]
                )
                for k, v in data.future_features.items()
            }

            train_prices = _splice_noncontiguous_prices(data.prices, train_indices)
            train_data = MarketData(
                prices=train_prices,
                features={k: v.loc[train_dates] for k, v in data.features.items()}
                if data.features
                else {},
                future_features=train_futures,
                cross_sectional=data.cross_sectional,
                risk_free_rate=data.risk_free_rate.loc[train_dates]
                if isinstance(data.risk_free_rate, pd.Series)
                else data.risk_free_rate,
            )

            test_data = MarketData(
                prices=data.prices.loc[test_dates],
                features={k: v.loc[test_dates] for k, v in data.features.items()}
                if data.features
                else {},
                future_features=test_futures,
                cross_sectional=data.cross_sectional,
                risk_free_rate=data.risk_free_rate.loc[test_dates]
                if isinstance(data.risk_free_rate, pd.Series)
                else data.risk_free_rate,
            )

            yield train_data, test_data
