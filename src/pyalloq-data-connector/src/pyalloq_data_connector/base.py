from abc import ABC, abstractmethod
import datetime as dt
import warnings

import pandas as pd
from pyalloq_core.data import MarketData


class BaseDataClient(ABC):
    """
    Abstract base class for all third-party data providers.
    Ensures raw API data is always converted to MarketData format.
    """

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key

    @abstractmethod
    def fetch_raw_data(
        self,
        tickers: list[str],
        start_date: dt.datetime,
        end_date: dt.datetime,
    ) -> dict[str, pd.DataFrame]:
        """
        Fetches OHLCV data from the provider and packages it into MarketData.

        Args:
            tickers: List of asset symbols (e.g., ['AAPL', 'MSFT'])
            start_date: YYYY-MM-DD string
            end_date: YYYY-MM-DD string

        Returns:
            MarketData: The standardized PyAlloq data container.
        """
        pass

    def get_market_data(
        self,
        tickers: list[str],
        start: dt.datetime | dt.date | str,
        end: dt.datetime | dt.date | str,
        *,
        max_ffill_gap: int = 5,
    ) -> MarketData:
        """
        The orchestrator method. Standardizes vendor data into aligned T x N matrices
        without forward-filling past a ticker's last valid quote (preventing delisted
        assets from appearing risk-free) or backfilling before its first valid quote.
        """
        start_dt = pd.Timestamp(start).to_pydatetime()
        end_dt = pd.Timestamp(end).to_pydatetime()
        raw_dict = self.fetch_raw_data(tickers, start_dt, end_dt)

        closes, volumes, opens, highs, lows = {}, {}, {}, {}, {}
        all_dates = pd.DatetimeIndex([])

        for ticker, df in raw_dict.items():
            df.columns = [str(c).lower() for c in df.columns]

            close_col = df.get("close", df.get("adj close"))
            if close_col is not None:
                closes[ticker] = close_col
            if "volume" in df.columns:
                volumes[ticker] = df["volume"]
            if "open" in df.columns:
                opens[ticker] = df["open"]
            if "high" in df.columns:
                highs[ticker] = df["high"]
            if "low" in df.columns:
                lows[ticker] = df["low"]

            dt_index = pd.to_datetime(df.index)
            all_dates = all_dates.union(dt_index)

        all_dates = all_dates.sort_values()

        def build_and_align(series_dict: dict, fill_method: str) -> pd.DataFrame:
            if not series_dict:
                return pd.DataFrame()

            df = pd.DataFrame(series_dict)
            df = df.reindex(all_dates)

            if fill_method == "ffill":
                out = df.copy()
                for col in out.columns:
                    s = out[col]
                    first_valid = s.first_valid_index()
                    last_valid = s.last_valid_index()
                    if first_valid is None or last_valid is None:
                        continue
                    interior = s.loc[first_valid:last_valid].ffill(limit=max_ffill_gap)
                    out.loc[first_valid:last_valid, col] = interior
                return out
            elif fill_method == "zero":
                out = df.copy()
                for col in out.columns:
                    s = out[col]
                    first_valid = s.first_valid_index()
                    last_valid = s.last_valid_index()
                    if first_valid is None or last_valid is None:
                        continue
                    out.loc[first_valid:last_valid, col] = s.loc[
                        first_valid:last_valid
                    ].fillna(0.0)
                return out
            return df

        prices_df = build_and_align(closes, fill_method="ffill")

        features = {}
        if volumes:
            features["volume"] = build_and_align(volumes, fill_method="zero")
        if opens:
            features["open"] = build_and_align(opens, fill_method="ffill")
        if highs:
            features["high"] = build_and_align(highs, fill_method="ffill")
        if lows:
            features["low"] = build_and_align(lows, fill_method="ffill")

        valid_indices = prices_df.dropna(how="all").index
        prices_df = prices_df.loc[valid_indices]

        for key in features:
            features[key] = features[key].loc[valid_indices]

        if len(valid_indices) > 0:
            early_end: list[str] = []
            late_start: list[str] = []
            for col in prices_df.columns:
                fv = prices_df[col].first_valid_index()
                lv = prices_df[col].last_valid_index()
                if lv is not None and lv < valid_indices[-1]:
                    early_end.append(str(col))
                if fv is not None and fv > valid_indices[0]:
                    late_start.append(str(col))
            if early_end:
                warnings.warn(
                    f"Ticker(s) ended before the end of the dataset (possible delisting): {early_end}. "
                    "Prices after each ticker's last valid quote are left as NaN.",
                    UserWarning,
                    stacklevel=2,
                )
            if late_start:
                warnings.warn(
                    f"Ticker(s) started after the beginning of the dataset (late listing): {late_start}. "
                    "Prices before each ticker's first valid quote are left as NaN.",
                    UserWarning,
                    stacklevel=2,
                )

        return MarketData(prices=prices_df, features=features)
