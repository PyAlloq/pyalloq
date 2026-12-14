"""CCXT crypto derivatives connector (historical funding + live OI/orderbook)."""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from pyalloq_core.exogenous import ExogenousDataset
from pyalloq_core.features import FeatureRole, FeatureScope

from pyalloq_data_connector.exogenous_base import BaseExogenousClient


class CCXTDerivativesClient(BaseExogenousClient):
    """Crypto perpetual derivatives client backed by ``ccxt``.

    Requires optional extra ``pip install pyalloq-data-connector[crypto]``
    (or an injectable ``exchange`` object for testing).

    Explicitly separates backtestable vs. live-only data:
    - :meth:`fetch` (**backtestable**): fetches historical perpetual funding rate
      settlements via ``fetch_funding_rate_history`` and aggregates daily
      ``perp_funding_rate`` with exact UTC settlement ``release_timestamp``.
    - :meth:`fetch_live_snapshot` (**live-only**): captures current
      ``open_interest`` and L2 ``book_imbalance`` snapshots; cannot be
      backfilled historically from standard exchange REST APIs.
    """

    scope = FeatureScope.ASSET
    role = FeatureRole.RISK
    source = "ccxt_derivatives"
    default_frequency = "daily"
    default_availability_lag_minutes = 0

    def __init__(
        self,
        *,
        exchange_id: str = "binanceusdm",
        exchange: Any | None = None,
        depth_limit: int = 20,
        rate_limit_seconds: float = 0.1,
        **kwargs: object,
    ) -> None:
        super().__init__(rate_limit_seconds=rate_limit_seconds, **kwargs)  # type: ignore[arg-type]
        self.exchange_id = str(exchange_id)
        self._exchange = exchange
        self.depth_limit = max(1, int(depth_limit))

    def _get_exchange(self) -> Any:
        if self._exchange is not None:
            return self._exchange
        try:
            import ccxt
        except ImportError as exc:
            raise ImportError(
                "CCXTDerivativesClient requires optional dependency 'ccxt'. "
                "Install with: pip install 'pyalloq-data-connector[crypto]'"
            ) from exc
        if not hasattr(ccxt, self.exchange_id):
            raise ValueError(f"Unknown CCXT exchange id: {self.exchange_id!r}")
        cls = getattr(ccxt, self.exchange_id)
        self._exchange = cls({"enableRateLimit": True})
        return self._exchange

    def value_columns(self, df: pd.DataFrame) -> tuple[str, ...]:
        return ("perp_funding_rate",)

    def fetch_raw(
        self,
        start: dt.datetime,
        end: dt.datetime,
        *,
        tickers: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        cols = [
            "observation_date",
            "release_timestamp",
            "ticker",
            "perp_funding_rate",
        ]
        if not tickers:
            raise ValueError(
                "CCXTDerivativesClient.fetch requires a non-empty `tickers` (symbols) list."
            )

        ex = self._get_exchange()
        since_ms = int(start.timestamp() * 1000)
        end_ms = int((end + dt.timedelta(days=1)).timestamp() * 1000)

        rows: list[dict[str, Any]] = []
        for sym in tickers:
            cursor_ms = since_ms
            while cursor_ms < end_ms:
                self._throttle()
                batch = ex.fetch_funding_rate_history(sym, since=cursor_ms, limit=1000)
                if not batch:
                    break
                last_ts = cursor_ms
                for entry in batch:
                    ts_ms = int(entry.get("timestamp", 0) or 0)
                    rate = entry.get("fundingRate")
                    if ts_ms <= 0 or rate is None or ts_ms > end_ms:
                        continue
                    ts_utc = pd.Timestamp(ts_ms, unit="ms", tz="UTC")
                    rows.append(
                        {
                            "observation_date": ts_utc.normalize(),
                            "release_timestamp": ts_utc,
                            "ticker": str(sym).upper(),
                            "perp_funding_rate": float(rate),
                        }
                    )
                    last_ts = max(last_ts, ts_ms)
                if last_ts <= cursor_ms or len(batch) < 1000:
                    break
                cursor_ms = last_ts + 1

        if not rows:
            return pd.DataFrame(columns=cols)

        df = pd.DataFrame(rows)
        grouped = (
            df.groupby(["observation_date", "ticker"], as_index=False)
            .agg(
                release_timestamp=("release_timestamp", "max"),
                perp_funding_rate=("perp_funding_rate", "sum"),
            )
            .sort_values(["observation_date", "ticker"])
            .reset_index(drop=True)
        )
        return grouped[cols]

    def fetch_live_snapshot(self, tickers: Sequence[str]) -> ExogenousDataset:
        """Capture live-only open interest and L2 order-book imbalance snapshot.

        .. warning::
            Live snapshot only — exchange REST APIs do not provide deep historical
            order-book snapshots or long-horizon open interest for backtesting
            unless recorded forward over time.
        """
        if not tickers:
            raise ValueError("fetch_live_snapshot requires a non-empty `tickers` list.")
        ex = self._get_exchange()
        capture_ts = pd.Timestamp.now(tz="UTC")
        obs_dt = capture_ts.normalize()

        records: list[dict[str, Any]] = []
        for sym in tickers:
            self._throttle()
            oi_val = float("nan")
            if hasattr(ex, "fetch_open_interest"):
                oi_resp = ex.fetch_open_interest(sym)
                if isinstance(oi_resp, dict):
                    raw_oi = oi_resp.get("openInterestAmount") or oi_resp.get(
                        "openInterestValue"
                    )
                    if raw_oi is not None:
                        oi_val = float(raw_oi)

            imb_val = 0.0
            if hasattr(ex, "fetch_order_book"):
                ob = ex.fetch_order_book(sym, limit=self.depth_limit)
                bids = ob.get("bids", []) if isinstance(ob, dict) else []
                asks = ob.get("asks", []) if isinstance(ob, dict) else []
                bid_sz = float(np.sum([float(b[1]) for b in bids])) if bids else 0.0
                ask_sz = float(np.sum([float(a[1]) for a in asks])) if asks else 0.0
                denom = bid_sz + ask_sz
                imb_val = (bid_sz - ask_sz) / denom if denom > 1e-12 else 0.0

            records.append(
                {
                    "observation_date": obs_dt,
                    "release_timestamp": capture_ts,
                    "ticker": str(sym).upper(),
                    "open_interest": oi_val,
                    "book_imbalance": float(imb_val),
                }
            )

        return ExogenousDataset(
            data=pd.DataFrame(records),
            value_cols=("open_interest", "book_imbalance"),
            scope=FeatureScope.ASSET,
            role=self.role,
            source=f"{self.source}_live",
            frequency="snapshot",
            ticker_col="ticker",
            metadata={"live_only": True},
        )


__all__ = ["CCXTDerivativesClient"]
