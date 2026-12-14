"""Databento intraday-to-daily microstructure connector with local disk caching."""

from __future__ import annotations

import datetime as dt
import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from pyalloq_data_connector.exogenous_base import NY_TZ
from pyalloq_data_connector.microstructure.base import BaseMicrostructureClient


class DatabentoMicrostructureClient(BaseMicrostructureClient):
    """Intraday-to-daily LOB & tick reduction client backed by Databento.

    Requires optional extra ``pip install pyalloq-data-connector[microstructure]``
    (or an injectable ``historical_client`` for testing). Defaults to
    ``dataset="DBEQ.BASIC"`` and ``schema="tbbo"`` to minimize credit burn, and
    supports local CSV caching via ``cache_dir`` so repeated backtests never
    re-query paid schemas.

    .. note::
        Off-exchange TRF ``dark_pool_ratio`` is populated only when the chosen
        dataset/schema includes SIP TRF venue codes (e.g., ``venue="D"``). Using
        full depth schemas such as ``mbp-10`` across large universes consumes
        significantly more Databento credits than ``tbbo`` or ``trades``.
    """

    source = "databento_microstructure"
    default_frequency = "daily"
    default_availability_lag_minutes = 0

    def __init__(
        self,
        *,
        api_key: str | None = None,
        dataset: str = "DBEQ.BASIC",
        schema: str = "tbbo",
        cache_dir: str | Path | None = None,
        n_vpin_buckets: int = 50,
        historical_client: Any | None = None,
        **kwargs: object,
    ) -> None:
        super().__init__(api_key=api_key, **kwargs)  # type: ignore[arg-type]
        self.dataset = str(dataset)
        self.schema = str(schema)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.n_vpin_buckets = max(1, int(n_vpin_buckets))
        self._historical_client = historical_client

    def _get_client(self) -> Any:
        if self._historical_client is not None:
            return self._historical_client
        try:
            import databento as db
        except ImportError as exc:
            raise ImportError(
                "DatabentoMicrostructureClient requires optional dependency 'databento'. "
                "Install with: pip install 'pyalloq-data-connector[microstructure]'"
            ) from exc
        self._historical_client = db.Historical(key=self.api_key)
        return self._historical_client

    def _cache_path(
        self, start: dt.datetime, end: dt.datetime, tickers: Sequence[str]
    ) -> Path | None:
        if self.cache_dir is None:
            return None
        key_raw = f"{self.dataset}|{self.schema}|{start.date()}|{end.date()}|{','.join(sorted(tickers))}"
        digest = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:16]
        return self.cache_dir / f"databento_{digest}.csv"

    def value_columns(self, df: pd.DataFrame) -> tuple[str, ...]:
        candidates = (
            "order_flow_imbalance",
            "book_imbalance",
            "vpin",
            "dark_pool_ratio",
        )
        present = tuple(c for c in candidates if c in df.columns)
        return present if present else ("vpin",)

    def fetch_raw(
        self,
        start: dt.datetime,
        end: dt.datetime,
        *,
        tickers: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        if not tickers:
            raise ValueError(
                "DatabentoMicrostructureClient.fetch requires a non-empty `tickers` list."
            )
        norm_tickers = [str(t).strip().upper() for t in tickers if str(t).strip()]
        cache_file = self._cache_path(start, end, norm_tickers)
        if cache_file is not None and cache_file.exists():
            cached = pd.read_csv(cache_file)
            if not cached.empty:
                cached["observation_date"] = pd.to_datetime(
                    cached["observation_date"], utc=True
                )
                cached["release_timestamp"] = pd.to_datetime(
                    cached["release_timestamp"], utc=True
                )
            return cached

        client = self._get_client()
        store = client.timeseries.get_range(
            dataset=self.dataset,
            symbols=norm_tickers,
            schema=self.schema,
            start=start.date().isoformat(),
            end=(end.date() + dt.timedelta(days=1)).isoformat(),
        )
        raw_df = store.to_df() if hasattr(store, "to_df") else pd.DataFrame(store)
        if raw_df.empty:
            return pd.DataFrame(
                columns=["observation_date", "release_timestamp", "ticker", "vpin"]
            )

        df = raw_df.reset_index() if "ts_event" not in raw_df.columns else raw_df.copy()
        if "symbol" in df.columns and "ticker" not in df.columns:
            df["ticker"] = df["symbol"]
        if "ts_recv" in df.columns and "ts_event" not in df.columns:
            df["ts_event"] = df["ts_recv"]
        # Normalize Databento *_00 L1 quote columns when present
        rename_map = {
            "bid_px_00": "bid_px",
            "ask_px_00": "ask_px",
            "bid_sz_00": "bid_sz",
            "ask_sz_00": "ask_sz",
        }
        df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

        reduced: pd.DataFrame | None = None
        if {"bid_px", "bid_sz", "ask_px", "ask_sz"}.issubset(df.columns):
            ofi_df = self.aggregate_ofi(df)
            imb_df = self.aggregate_book_imbalance(df)
            reduced = ofi_df.merge(
                imb_df, on=["observation_date", "ticker"], how="outer"
            )

        if {"price", "size"}.issubset(df.columns):
            vpin_df = self.aggregate_vpin(df, n_buckets=self.n_vpin_buckets)
            reduced = (
                vpin_df
                if reduced is None
                else reduced.merge(
                    vpin_df, on=["observation_date", "ticker"], how="outer"
                )
            )

        if {"venue", "size"}.issubset(df.columns):
            trf_df = self.aggregate_trf_dark_pool_ratio(df)
            reduced = (
                trf_df
                if reduced is None
                else reduced.merge(
                    trf_df, on=["observation_date", "ticker"], how="outer"
                )
            )

        if reduced is None or reduced.empty:
            return pd.DataFrame(
                columns=["observation_date", "release_timestamp", "ticker", "vpin"]
            )

        reduced["release_timestamp"] = [
            pd.Timestamp(
                dt.datetime(
                    pd.Timestamp(obs).year,
                    pd.Timestamp(obs).month,
                    pd.Timestamp(obs).day,
                    16,
                    30,
                    tzinfo=NY_TZ,
                ).astimezone(dt.UTC)
            )
            for obs in reduced["observation_date"]
        ]
        val_cols = self.value_columns(reduced)
        reduced = (
            reduced[["observation_date", "release_timestamp", "ticker", *val_cols]]
            .sort_values(["observation_date", "ticker"])
            .reset_index(drop=True)
        )

        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            reduced.to_csv(cache_file, index=False)

        return reduced


__all__ = ["DatabentoMicrostructureClient"]
