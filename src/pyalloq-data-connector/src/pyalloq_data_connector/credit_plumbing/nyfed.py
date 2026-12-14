"""NY Fed Markets Data API connector for SOFR, BGCR, TGCR, EFFR, and OBFR."""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence

import pandas as pd
from pyalloq_core.features import FeatureRole, FeatureScope

from pyalloq_data_connector.exogenous_base import (
    BaseExogenousClient,
    next_us_business_day_et_utc,
)

_NYFED_RATES_SEARCH_URL = "https://markets.newyorkfed.org/api/rates/all/search.json"
_SUPPORTED_RATES = ("SOFR", "BGCR", "TGCR", "EFFR", "OBFR")


class NYFedPlumbingClient(BaseExogenousClient):
    """Zero-key client for NY Fed daily reference rates and repo plumbing spreads.

    Fetches daily secured/unsecured funding rates (``SOFR``, ``BGCR``, ``TGCR``,
    ``EFFR``, ``OBFR``) from ``markets.newyorkfed.org/api``, converts reported
    percentage points to decimal yields (e.g. ``5.30% -> 0.053``), computes
    ``sofr_bgcr_spread`` and ``sofr_effr_spread``, and stamps ``release_timestamp``
    at T+1 08:00 America/New_York (converted to UTC).
    """

    scope = FeatureScope.MACRO
    role = FeatureRole.REGIME
    source = "nyfed_markets"
    default_frequency = "daily"
    default_availability_lag_minutes = 0

    def __init__(
        self,
        *,
        rate_types: Sequence[str] = _SUPPORTED_RATES,
        rate_limit_seconds: float = 0.1,
        **kwargs: object,
    ) -> None:
        super().__init__(rate_limit_seconds=rate_limit_seconds, **kwargs)  # type: ignore[arg-type]
        self.rate_types = tuple(str(r).strip().upper() for r in rate_types)

    def value_columns(self, df: pd.DataFrame) -> tuple[str, ...]:
        cols = [f"{r.lower()}_rate" for r in self.rate_types]
        if "sofr_rate" in cols and "bgcr_rate" in cols:
            cols.append("sofr_bgcr_spread")
        if "sofr_rate" in cols and "effr_rate" in cols:
            cols.append("sofr_effr_spread")
        present = [c for c in cols if c in df.columns]
        return tuple(present) if present else tuple(cols)

    def fetch_raw(
        self,
        start: dt.datetime,
        end: dt.datetime,
        *,
        tickers: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        payload = self._get_json(
            _NYFED_RATES_SEARCH_URL,
            params={
                "startDate": start.date().isoformat(),
                "endDate": end.date().isoformat(),
            },
        )
        rows = payload.get("refRates", []) if isinstance(payload, dict) else []
        expected_cols = [f"{r.lower()}_rate" for r in self.rate_types]
        if "sofr_rate" in expected_cols and "bgcr_rate" in expected_cols:
            expected_cols.append("sofr_bgcr_spread")
        if "sofr_rate" in expected_cols and "effr_rate" in expected_cols:
            expected_cols.append("sofr_effr_spread")

        if not rows:
            empty_cols = ["observation_date", "release_timestamp", *expected_cols]
            return pd.DataFrame(columns=empty_cols)

        records: list[dict[str, object]] = []
        allowed = set(self.rate_types)
        for item in rows:
            rate_type = str(item.get("type", "")).strip().upper()
            if rate_type not in allowed:
                continue
            eff_date = item.get("effectiveDate")
            pct_val = item.get("percentRate")
            if eff_date is None or pct_val is None:
                continue
            records.append(
                {
                    "observation_date": pd.Timestamp(eff_date, tz="UTC"),
                    "rate_col": f"{rate_type.lower()}_rate",
                    "value": float(pct_val) / 100.0,
                }
            )

        if not records:
            empty_cols = ["observation_date", "release_timestamp", *expected_cols]
            return pd.DataFrame(columns=empty_cols)

        raw_long = pd.DataFrame(records)
        pivoted = (
            raw_long.pivot_table(
                index="observation_date",
                columns="rate_col",
                values="value",
                aggfunc="last",
            )
            .sort_index()
            .reset_index()
        )
        pivoted.columns.name = None

        for col in [f"{r.lower()}_rate" for r in self.rate_types]:
            if col not in pivoted.columns:
                pivoted[col] = float("nan")

        if "sofr_rate" in pivoted.columns and "bgcr_rate" in pivoted.columns:
            pivoted["sofr_bgcr_spread"] = pivoted["sofr_rate"] - pivoted["bgcr_rate"]
        if "sofr_rate" in pivoted.columns and "effr_rate" in pivoted.columns:
            pivoted["sofr_effr_spread"] = pivoted["sofr_rate"] - pivoted["effr_rate"]

        pivoted["release_timestamp"] = [
            next_us_business_day_et_utc(obs, hour=8, minute=0, include_good_friday=True)
            for obs in pivoted["observation_date"]
        ]
        ordered = ["observation_date", "release_timestamp", *expected_cols]
        return pivoted[ordered]


__all__ = ["NYFedPlumbingClient"]
