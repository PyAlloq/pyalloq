"""OFR Short-Term Funding Monitor API connector for tri-party and DVP repo rates."""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd
from pyalloq_core.features import FeatureRole, FeatureScope

from pyalloq_data_connector.exogenous_base import (
    BaseExogenousClient,
    next_us_business_day_et_utc,
)

_OFR_TIMESERIES_URL = "https://data.financialresearch.gov/v1/series/timeseries"
DEFAULT_OFR_MNEMONICS: dict[str, str] = {
    "FNYR-SOFR-A": "ofr_sofr",
    "REPO-TRI_AR_OO-P": "ofr_triparty_repo",
    "REPO-DVP_AR_OO-P": "ofr_dvp_repo",
}


def _parse_ofr_payload(payload: Any) -> list[tuple[pd.Timestamp, float]]:
    """Defensively parse OFR v1 timeseries JSON responses across array/object formats."""
    series_items: Any = payload
    if isinstance(payload, dict):
        if "timeseries" in payload:
            ts_obj = payload["timeseries"]
            series_items = (
                ts_obj.get("aggregation", []) if isinstance(ts_obj, dict) else ts_obj
            )
        elif "data" in payload:
            series_items = payload["data"]

    if not isinstance(series_items, list):
        return []

    out: list[tuple[pd.Timestamp, float]] = []
    for entry in series_items:
        raw_dt: Any = None
        raw_val: Any = None
        if isinstance(entry, (list, tuple)) and len(entry) >= 2:
            raw_dt, raw_val = entry[0], entry[1]
        elif isinstance(entry, dict):
            raw_dt = entry.get("date") or entry.get("observation_date")
            raw_val = entry.get("value")
        if raw_dt is None or raw_val is None:
            continue
        try:
            val_float = float(raw_val)
        except (TypeError, ValueError):
            continue
        out.append((pd.Timestamp(raw_dt, tz="UTC"), val_float / 100.0))
    return out


class OFRFundingClient(BaseExogenousClient):
    """Zero-key client for the Office of Financial Research Short-Term Funding Monitor.

    Pulls tri-party repo, DVP repo, and SOFR series from
    ``data.financialresearch.gov/v1/series/timeseries``, converts percentages to
    decimal yields, computes ``repo_spread = ofr_dvp_repo - ofr_triparty_repo``
    when both series are enabled, and stamps ``release_timestamp`` at T+1 16:00 ET UTC.
    """

    scope = FeatureScope.MACRO
    role = FeatureRole.REGIME
    source = "ofr_stfm"
    default_frequency = "daily"
    default_availability_lag_minutes = 0

    def __init__(
        self,
        *,
        mnemonics: Mapping[str, str] | None = None,
        rate_limit_seconds: float = 0.1,
        **kwargs: object,
    ) -> None:
        super().__init__(rate_limit_seconds=rate_limit_seconds, **kwargs)  # type: ignore[arg-type]
        self.mnemonics = (
            dict(mnemonics) if mnemonics is not None else dict(DEFAULT_OFR_MNEMONICS)
        )
        if not self.mnemonics:
            raise ValueError("OFRFundingClient requires at least one mnemonic mapping.")

    def value_columns(self, df: pd.DataFrame) -> tuple[str, ...]:
        cols = list(self.mnemonics.values())
        if "ofr_dvp_repo" in cols and "ofr_triparty_repo" in cols:
            cols.append("repo_spread")
        present = [c for c in cols if c in df.columns]
        return tuple(present) if present else tuple(cols)

    def fetch_raw(
        self,
        start: dt.datetime,
        end: dt.datetime,
        *,
        tickers: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        merged: pd.DataFrame | None = None
        for mnemonic, col_name in self.mnemonics.items():
            payload = self._get_json(
                _OFR_TIMESERIES_URL,
                params={
                    "mnemonic": mnemonic,
                    "start_date": start.date().isoformat(),
                    "end_date": end.date().isoformat(),
                },
            )
            pairs = _parse_ofr_payload(payload)
            df_one = pd.DataFrame(pairs, columns=["observation_date", col_name])
            if not df_one.empty:
                df_one = df_one.drop_duplicates(
                    subset=["observation_date"], keep="last"
                )
            if merged is None:
                merged = df_one
            else:
                merged = merged.merge(df_one, on="observation_date", how="outer")

        expected_cols = list(self.mnemonics.values())
        if "ofr_dvp_repo" in expected_cols and "ofr_triparty_repo" in expected_cols:
            expected_cols.append("repo_spread")

        if merged is None or merged.empty:
            return pd.DataFrame(
                columns=["observation_date", "release_timestamp", *expected_cols]
            )

        merged = merged.sort_values("observation_date").reset_index(drop=True)
        for col_name in self.mnemonics.values():
            if col_name not in merged.columns:
                merged[col_name] = float("nan")

        if "ofr_dvp_repo" in merged.columns and "ofr_triparty_repo" in merged.columns:
            merged["repo_spread"] = merged["ofr_dvp_repo"] - merged["ofr_triparty_repo"]

        merged["release_timestamp"] = [
            next_us_business_day_et_utc(
                obs, hour=16, minute=0, include_good_friday=True
            )
            for obs in merged["observation_date"]
        ]
        return merged[["observation_date", "release_timestamp", *expected_cols]]


__all__ = ["DEFAULT_OFR_MNEMONICS", "OFRFundingClient"]
