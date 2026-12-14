"""Option-chain connector emitting schemas compatible with DealerGEXAndOITransformer."""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import yfinance as yf
from pyalloq_core.features import FeatureRole, FeatureScope

from pyalloq_data_connector.exogenous_base import NY_TZ, BaseExogenousClient

OptionChainMode = Literal["local", "yahoo"]


class OptionChainClient(BaseExogenousClient):
    """Option-chain & open-interest connector feeding ``DealerGEXAndOITransformer``.

    Supports two modes:
    - ``mode="local"``: reads historical option-chain snapshots from ``source_path``
      (CSV/Parquet) or an in-memory ``option_chain_df`` with columns
      ``["date", "ticker", "expiration", "strike", "option_type", "open_interest"]``
      (plus optional ``"iv"``, ``"gamma"``, ``"volume"``, ``"quote_timestamp"``).
    - ``mode="yahoo"``: fetches current option chains via ``yfinance`` (**live
      snapshot only**; Yahoo Finance does not provide historical option chains).
    """

    scope = FeatureScope.ASSET
    role = FeatureRole.RISK
    source = "options_chain"
    default_frequency = "daily"
    default_availability_lag_minutes = 0

    def __init__(
        self,
        *,
        mode: OptionChainMode = "local",
        source_path: str | Path | None = None,
        option_chain_df: pd.DataFrame | None = None,
        max_expirations: int = 4,
        **kwargs: object,
    ) -> None:
        if mode not in ("local", "yahoo"):
            raise ValueError("OptionChainClient `mode` must be 'local' or 'yahoo'.")
        if mode == "local" and source_path is None and option_chain_df is None:
            raise ValueError(
                "OptionChainClient(mode='local') requires `source_path` or `option_chain_df`."
            )
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.mode: OptionChainMode = mode
        self.source_path = Path(source_path) if source_path is not None else None
        self._option_chain_df = (
            option_chain_df.copy() if option_chain_df is not None else None
        )
        self.max_expirations = max(1, int(max_expirations))

    def _load_local_chain(self) -> pd.DataFrame:
        if self._option_chain_df is not None:
            df = self._option_chain_df.copy()
        else:
            assert self.source_path is not None
            if self.source_path.suffix.lower() in (".parquet", ".pq"):
                df = pd.read_parquet(self.source_path)
            else:
                df = pd.read_csv(self.source_path)

        req = {"date", "ticker", "expiration", "strike", "option_type", "open_interest"}
        missing = req - set(df.columns)
        if missing:
            raise ValueError(
                f"Option chain table missing required columns: {sorted(missing)}"
            )
        df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
        return df

    def _fetch_yahoo_chain(self, tickers: Sequence[str]) -> pd.DataFrame:
        now_utc = pd.Timestamp.now(tz="UTC")
        today_str = now_utc.date().isoformat()
        rows: list[pd.DataFrame] = []
        for tkr in tickers:
            yt = yf.Ticker(tkr)
            exps = list(getattr(yt, "options", []) or [])[: self.max_expirations]
            for exp in exps:
                chain = yt.option_chain(exp)
                for opt_type, sub in (("call", chain.calls), ("put", chain.puts)):
                    if sub is None or sub.empty:
                        continue
                    part = pd.DataFrame(
                        {
                            "date": today_str,
                            "ticker": str(tkr).upper(),
                            "expiration": exp,
                            "strike": pd.to_numeric(sub["strike"], errors="coerce"),
                            "option_type": opt_type,
                            "open_interest": pd.to_numeric(
                                sub.get("openInterest", 0.0), errors="coerce"
                            ).fillna(0.0),
                            "iv": pd.to_numeric(
                                sub.get("impliedVolatility", float("nan")),
                                errors="coerce",
                            ),
                            "volume": pd.to_numeric(
                                sub.get("volume", 0.0), errors="coerce"
                            ).fillna(0.0),
                            "quote_timestamp": now_utc,
                        }
                    )
                    rows.append(part)
        if not rows:
            return pd.DataFrame(
                columns=[
                    "date",
                    "ticker",
                    "expiration",
                    "strike",
                    "option_type",
                    "open_interest",
                    "iv",
                    "volume",
                    "quote_timestamp",
                ]
            )
        return pd.concat(rows, ignore_index=True)

    def fetch_option_chain(
        self,
        tickers: Sequence[str] | None = None,
        *,
        start: dt.datetime | pd.Timestamp | str | None = None,
        end: dt.datetime | pd.Timestamp | str | None = None,
    ) -> pd.DataFrame:
        """Return raw option-chain contracts compatible with ``DealerGEXAndOITransformer``."""
        if self.mode == "local":
            df = self._load_local_chain()
        else:
            if not tickers:
                raise ValueError(
                    "OptionChainClient(mode='yahoo') requires a non-empty `tickers` list."
                )
            df = self._fetch_yahoo_chain([str(t).strip().upper() for t in tickers])

        if df.empty:
            return df
        if tickers:
            t_set = {str(t).strip().upper() for t in tickers}
            df = df[df["ticker"].isin(t_set)]
        if start is not None:
            s_d = pd.Timestamp(start).normalize().tz_localize(None)
            d_norm = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
            df = df[d_norm >= s_d]
        if end is not None:
            e_d = pd.Timestamp(end).normalize().tz_localize(None)
            d_norm = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
            df = df[d_norm <= e_d]
        return df.reset_index(drop=True)

    def value_columns(self, df: pd.DataFrame) -> tuple[str, ...]:
        return ("put_call_oi_ratio", "total_open_interest")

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
            "put_call_oi_ratio",
            "total_open_interest",
        ]
        chain_df = self.fetch_option_chain(tickers=tickers, start=start, end=end)
        if chain_df.empty:
            return pd.DataFrame(columns=cols)

        records: list[dict[str, Any]] = []
        has_quote_ts = "quote_timestamp" in chain_df.columns
        for (raw_dt, tkr), grp in chain_df.groupby(["date", "ticker"], sort=True):
            obs_ts = pd.Timestamp(str(raw_dt)[:10], tz="UTC")
            if has_quote_ts and grp["quote_timestamp"].notna().any():
                rel_ts = pd.to_datetime(grp["quote_timestamp"], utc=True).max()
            else:
                d_val = obs_ts.date()
                rel_ts = pd.Timestamp(
                    dt.datetime(
                        d_val.year, d_val.month, d_val.day, 16, 15, tzinfo=NY_TZ
                    ).astimezone(dt.UTC)
                )
            opt_t = grp["option_type"].astype(str).str.lower().str[0]
            oi = pd.to_numeric(grp["open_interest"], errors="coerce").fillna(0.0)
            call_oi = float(oi[opt_t == "c"].sum())
            put_oi = float(oi[opt_t == "p"].sum())
            records.append(
                {
                    "observation_date": obs_ts,
                    "release_timestamp": rel_ts,
                    "ticker": str(tkr).upper(),
                    "put_call_oi_ratio": put_oi / max(call_oi, 1e-8),
                    "total_open_interest": call_oi + put_oi,
                }
            )
        return pd.DataFrame(records, columns=cols)


__all__ = ["OptionChainClient", "OptionChainMode"]
