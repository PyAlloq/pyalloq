"""Point-in-time ALFRED/FRED credit spreads & yield-curve vintage connector."""

from __future__ import annotations

import datetime as dt
import os
from collections.abc import Mapping, Sequence

import pandas as pd
from pyalloq_core.features import FeatureRole, FeatureScope

from pyalloq_data_connector.exogenous_base import (
    NY_TZ,
    BaseExogenousClient,
    next_us_business_day_et_utc,
)

_FRED_OBSERVATIONS_URL = "https://api.stlouisfed.org/fred/series/observations"
DEFAULT_ALFRED_CREDIT_SERIES: dict[str, str] = {
    "BAMLH0A0HYM2": "hy_oas",
    "BAMLC0A0CM": "ig_oas",
    "BAMLH0A3HYC": "ccc_oas",
    "T10Y2Y": "curve_2s10s",
    "T10Y3M": "curve_3m10y",
}


class ALFREDCreditClient(BaseExogenousClient):
    """Vintage Point-in-Time ALFRED/FRED client for credit OAS spreads & yield curves.

    Unlike standard FRED queries (which silently return revised latest values and
    leak future revisions), ``ALFREDCreditClient`` requests vintage observations
    with ``realtime_start`` / ``realtime_end`` and stamps each observation's
    ``release_timestamp`` from its ALFRED ``realtime_start`` vintage date (16:00 ET
    UTC), preserving revisions so ``PointInTimeAligner(emit_revision_delta=True)``
    tracks credit-spread revisions cleanly.

    Requires a free FRED API key via ``api_key=`` or ``FRED_API_KEY``.
    """

    scope = FeatureScope.MACRO
    role = FeatureRole.REGIME
    source = "alfred_credit"
    default_frequency = "daily"
    default_availability_lag_minutes = 0

    def __init__(
        self,
        *,
        api_key: str | None = None,
        series_map: Mapping[str, str] | None = None,
        rate_limit_seconds: float = 0.2,
        **kwargs: object,
    ) -> None:
        resolved_key = api_key or os.environ.get("FRED_API_KEY")
        super().__init__(
            api_key=resolved_key,
            rate_limit_seconds=rate_limit_seconds,
            **kwargs,  # type: ignore[arg-type]
        )
        self.series_map = (
            dict(series_map)
            if series_map is not None
            else dict(DEFAULT_ALFRED_CREDIT_SERIES)
        )
        if not self.series_map:
            raise ValueError("ALFREDCreditClient requires at least one series mapping.")

    def value_columns(self, df: pd.DataFrame) -> tuple[str, ...]:
        cols = list(self.series_map.values())
        present = [c for c in cols if c in df.columns]
        return tuple(present) if present else tuple(cols)

    def fetch_raw(
        self,
        start: dt.datetime,
        end: dt.datetime,
        *,
        tickers: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        if not self.api_key:
            raise ValueError(
                "ALFREDCreditClient requires a FRED API key (pass `api_key=` or set `FRED_API_KEY`)."
            )

        start_str = start.date().isoformat()
        end_str = end.date().isoformat()
        expected_cols = list(self.series_map.values())

        series_frames: list[pd.DataFrame] = []
        for series_id, col_name in self.series_map.items():
            payload = self._get_json(
                _FRED_OBSERVATIONS_URL,
                params={
                    "series_id": series_id,
                    "api_key": self.api_key,
                    "file_type": "json",
                    "observation_start": start_str,
                    "observation_end": end_str,
                    "realtime_start": start_str,
                    "realtime_end": end_str,
                },
            )
            obs_list = (
                payload.get("observations", []) if isinstance(payload, dict) else []
            )
            rows: list[dict[str, object]] = []
            for item in obs_list:
                raw_obs = item.get("date")
                raw_val = item.get("value")
                if not raw_obs or raw_val in (None, "."):
                    continue
                try:
                    val_dec = float(raw_val) / 100.0
                except (TypeError, ValueError):
                    continue
                obs_ts = pd.Timestamp(str(raw_obs)[:10], tz="UTC")
                rt_raw = item.get("realtime_start")
                if rt_raw:
                    rt_d = pd.Timestamp(str(rt_raw)[:10]).date()
                    rel_ts = pd.Timestamp(
                        dt.datetime(
                            rt_d.year, rt_d.month, rt_d.day, 16, 0, tzinfo=NY_TZ
                        ).astimezone(dt.UTC)
                    )
                else:
                    rel_ts = next_us_business_day_et_utc(obs_ts, hour=16, minute=0)
                rows.append(
                    {
                        "observation_date": obs_ts,
                        "release_timestamp": rel_ts,
                        col_name: val_dec,
                    }
                )
            if rows:
                series_frames.append(pd.DataFrame(rows))

        if not series_frames:
            return pd.DataFrame(
                columns=["observation_date", "release_timestamp", *expected_cols]
            )

        merged = series_frames[0]
        for df_next in series_frames[1:]:
            merged = merged.merge(
                df_next,
                on=["observation_date", "release_timestamp"],
                how="outer",
            )

        merged = merged.sort_values(
            ["release_timestamp", "observation_date"]
        ).reset_index(drop=True)
        for col in expected_cols:
            if col not in merged.columns:
                merged[col] = float("nan")
        # Forward-fill across multi-series outer merges within chronological release order
        merged[expected_cols] = merged[expected_cols].ffill()
        return merged[["observation_date", "release_timestamp", *expected_cols]]


__all__ = ["DEFAULT_ALFRED_CREDIT_SERIES", "ALFREDCreditClient"]
