"""Intraday-to-daily microstructure aggregation base class."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from pyalloq_core.features import FeatureRole, FeatureScope

from pyalloq_data_connector.exogenous_base import BaseExogenousClient


class BaseMicrostructureClient(BaseExogenousClient):
    """Base exogenous client with pure-NumPy intraday-to-daily LOB & tick reductions."""

    scope = FeatureScope.ASSET
    role = FeatureRole.LIQUIDITY
    source = "microstructure"
    default_frequency = "daily"

    @staticmethod
    def aggregate_ofi(
        quotes_df: pd.DataFrame,
        *,
        ts_col: str = "ts_event",
        ticker_col: str = "ticker",
        bid_px_col: str = "bid_px",
        bid_sz_col: str = "bid_sz",
        ask_px_col: str = "ask_px",
        ask_sz_col: str = "ask_sz",
    ) -> pd.DataFrame:
        """Compute daily normalized Cont–Kukanov–Stoikov Order Flow Imbalance (OFI)."""
        cols = ["observation_date", "ticker", "order_flow_imbalance"]
        if quotes_df.empty:
            return pd.DataFrame(columns=cols)

        df = quotes_df.copy()
        df["_ts"] = pd.to_datetime(df[ts_col], utc=True)
        df["observation_date"] = df["_ts"].dt.normalize()
        df["ticker"] = df[ticker_col].astype(str).str.strip().str.upper()

        records: list[dict[str, object]] = []
        for (obs_dt, tkr), grp in df.groupby(["observation_date", "ticker"], sort=True):
            g = grp.sort_values("_ts")
            bp = g[bid_px_col].to_numpy(dtype=np.float64)
            bs = g[bid_sz_col].to_numpy(dtype=np.float64)
            ap = g[ask_px_col].to_numpy(dtype=np.float64)
            as_ = g[ask_sz_col].to_numpy(dtype=np.float64)
            if len(bp) < 2:
                ofi_norm = 0.0
            else:
                dbp = np.diff(bp)
                dap = np.diff(ap)
                e_bid = np.where(
                    dbp > 0.0,
                    bs[1:],
                    np.where(dbp == 0.0, bs[1:] - bs[:-1], -bs[:-1]),
                )
                e_ask = np.where(
                    dap > 0.0,
                    -as_[:-1],
                    np.where(dap == 0.0, as_[1:] - as_[:-1], as_[1:]),
                )
                ofi_sum = float(np.sum(e_bid - e_ask))
                denom = float(np.sum(bs[1:] + as_[1:]))
                ofi_norm = ofi_sum / denom if denom > 1e-12 else 0.0
            records.append(
                {
                    "observation_date": obs_dt,
                    "ticker": tkr,
                    "order_flow_imbalance": float(ofi_norm),
                }
            )
        return pd.DataFrame(records, columns=cols)

    @staticmethod
    def aggregate_book_imbalance(
        quotes_df: pd.DataFrame,
        *,
        ts_col: str = "ts_event",
        ticker_col: str = "ticker",
        bid_sz_col: str = "bid_sz",
        ask_sz_col: str = "ask_sz",
    ) -> pd.DataFrame:
        """Compute daily mean top-of-book size imbalance ``(bid_sz - ask_sz) / (bid_sz + ask_sz)``."""
        cols = ["observation_date", "ticker", "book_imbalance"]
        if quotes_df.empty:
            return pd.DataFrame(columns=cols)

        df = quotes_df.copy()
        df["observation_date"] = pd.to_datetime(df[ts_col], utc=True).dt.normalize()
        df["ticker"] = df[ticker_col].astype(str).str.strip().str.upper()
        bs = df[bid_sz_col].to_numpy(dtype=np.float64)
        as_ = df[ask_sz_col].to_numpy(dtype=np.float64)
        denom = bs + as_
        df["_imb"] = np.where(
            denom > 1e-12, (bs - as_) / np.where(denom > 1e-12, denom, 1.0), 0.0
        )
        grouped = (
            df[["observation_date", "ticker", "_imb"]]
            .groupby(["observation_date", "ticker"], as_index=False)
            .mean()
            .rename(columns={"_imb": "book_imbalance"})
        )
        return grouped[cols]

    @staticmethod
    def aggregate_vpin(
        trades_df: pd.DataFrame,
        *,
        n_buckets: int = 50,
        ts_col: str = "ts_event",
        ticker_col: str = "ticker",
        price_col: str = "price",
        size_col: str = "size",
        side_col: str | None = None,
    ) -> pd.DataFrame:
        """Compute daily Volume-Synchronized Probability of Informed Trading (VPIN)."""
        cols = ["observation_date", "ticker", "vpin"]
        if trades_df.empty:
            return pd.DataFrame(columns=cols)

        df = trades_df.copy()
        df["_ts"] = pd.to_datetime(df[ts_col], utc=True)
        df["observation_date"] = df["_ts"].dt.normalize()
        df["ticker"] = df[ticker_col].astype(str).str.strip().str.upper()

        records: list[dict[str, object]] = []
        for (obs_dt, tkr), grp in df.groupby(["observation_date", "ticker"], sort=True):
            g = grp.sort_values("_ts")
            sizes = np.clip(g[size_col].to_numpy(dtype=np.float64), 0.0, None)
            total_vol = float(np.sum(sizes))
            if total_vol <= 1e-12:
                records.append({"observation_date": obs_dt, "ticker": tkr, "vpin": 0.0})
                continue

            if side_col is not None and side_col in g.columns:
                raw_side = g[side_col].to_numpy()
                signs = np.zeros(len(g), dtype=np.float64)
                for idx, val in enumerate(raw_side):
                    s = str(val).strip().upper()
                    if s in ("B", "BUY", "1", "1.0"):
                        signs[idx] = 1.0
                    elif s in ("S", "SELL", "A", "-1", "-1.0"):
                        signs[idx] = -1.0
            else:
                px = g[price_col].to_numpy(dtype=np.float64)
                dp = np.diff(px, prepend=px[0])
                signs = np.sign(dp)
                # Forward-fill zero ticks via last non-zero tick direction
                last_sign = 1.0
                for idx in range(len(signs)):
                    if signs[idx] == 0.0:
                        signs[idx] = last_sign
                    else:
                        last_sign = float(signs[idx])

            buy_vol = np.where(signs >= 0.0, sizes, 0.0)
            sell_vol = np.where(signs < 0.0, sizes, 0.0)

            k_buckets = min(max(1, int(n_buckets)), len(sizes))
            bucket_vol = total_vol / float(k_buckets)
            cum_vol = np.cumsum(sizes)
            bucket_ids = np.minimum(
                k_buckets - 1,
                np.floor(
                    np.maximum(0.0, cum_vol - 1e-9) / max(bucket_vol, 1e-12)
                ).astype(int),
            )
            imbalances = np.zeros(k_buckets, dtype=np.float64)
            bucket_totals = np.zeros(k_buckets, dtype=np.float64)
            for b_id in range(k_buckets):
                mask = bucket_ids == b_id
                if np.any(mask):
                    bv = float(np.sum(buy_vol[mask]))
                    sv = float(np.sum(sell_vol[mask]))
                    imbalances[b_id] = abs(bv - sv)
                    bucket_totals[b_id] = bv + sv

            active_mask = bucket_totals > 1e-12
            vpin_val = (
                float(np.mean(imbalances[active_mask] / bucket_totals[active_mask]))
                if np.any(active_mask)
                else 0.0
            )
            records.append(
                {
                    "observation_date": obs_dt,
                    "ticker": tkr,
                    "vpin": float(np.clip(vpin_val, 0.0, 1.0)),
                }
            )
        return pd.DataFrame(records, columns=cols)

    @staticmethod
    def aggregate_trf_dark_pool_ratio(
        trades_df: pd.DataFrame,
        *,
        trf_codes: Sequence[str] = ("D", "TRF", "FINRA"),
        venue_col: str = "venue",
        size_col: str = "size",
        ts_col: str = "ts_event",
        ticker_col: str = "ticker",
    ) -> pd.DataFrame:
        """Compute daily off-exchange / TRF volume fraction (``dark_pool_ratio``)."""
        cols = ["observation_date", "ticker", "dark_pool_ratio"]
        if trades_df.empty or venue_col not in trades_df.columns:
            return pd.DataFrame(columns=cols)

        df = trades_df.copy()
        df["observation_date"] = pd.to_datetime(df[ts_col], utc=True).dt.normalize()
        df["ticker"] = df[ticker_col].astype(str).str.strip().str.upper()
        trf_set = {str(c).strip().upper() for c in trf_codes}
        sz = np.clip(df[size_col].to_numpy(dtype=np.float64), 0.0, None)
        is_trf = (
            df[venue_col].astype(str).str.strip().str.upper().isin(trf_set).to_numpy()
        )
        df["_total"] = sz
        df["_trf"] = np.where(is_trf, sz, 0.0)
        grouped = df.groupby(["observation_date", "ticker"], as_index=False)[
            ["_trf", "_total"]
        ].sum()
        tot = grouped["_total"].to_numpy(dtype=np.float64)
        trf = grouped["_trf"].to_numpy(dtype=np.float64)
        grouped["dark_pool_ratio"] = np.where(
            tot > 1e-12, trf / np.where(tot > 1e-12, tot, 1.0), 0.0
        )
        return grouped[cols]


__all__ = ["BaseMicrostructureClient"]
