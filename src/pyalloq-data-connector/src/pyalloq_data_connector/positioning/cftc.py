"""CFTC Commitments of Traders (COT) connector compatible with COTPositioningTransformer."""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from typing import Literal

import pandas as pd
from pyalloq_core.features import FeatureRole, FeatureScope

from pyalloq_data_connector.exogenous_base import (
    BaseExogenousClient,
    cftc_release_et_utc,
)

ReportType = Literal["legacy", "disaggregated", "tff"]

_CFTC_SPECS: dict[ReportType, dict[str, str]] = {
    "legacy": {
        "url": "https://publicreporting.cftc.gov/resource/6dca-aqww.json",
        "noncomm_long": "noncomm_positions_long_all",
        "noncomm_short": "noncomm_positions_short_all",
        "comm_long": "comm_positions_long_all",
        "comm_short": "comm_positions_short_all",
        "open_interest": "open_interest_all",
    },
    "disaggregated": {
        "url": "https://publicreporting.cftc.gov/resource/72hh-3qpy.json",
        "noncomm_long": "m_money_positions_long_all",
        "noncomm_short": "m_money_positions_short_all",
        "comm_long": "prod_merc_positions_long",
        "comm_short": "prod_merc_positions_short",
        "open_interest": "open_interest_all",
    },
    "tff": {
        "url": "https://publicreporting.cftc.gov/resource/gpe5-46if.json",
        "noncomm_long": "lev_money_positions_long",
        "noncomm_short": "lev_money_positions_short",
        "comm_long": "dealer_positions_long_all",
        "comm_short": "dealer_positions_short_all",
        "open_interest": "open_interest_all",
    },
}

_VALUE_COLS = (
    "noncomm_long",
    "noncomm_short",
    "comm_long",
    "comm_short",
    "open_interest",
)


class CFTCCOTClient(BaseExogenousClient):
    """Zero-key client for CFTC Commitments of Traders (Legacy, Disaggregated, TFF).

    Emits the exact schema consumed by ``COTPositioningTransformer``
    (``observation_date``, ``release_timestamp``, ``noncomm_long``,
    ``noncomm_short``, ``comm_long``, ``comm_short``, ``open_interest``) with
    holiday-aware Friday 15:30 ET UTC release timestamps.
    """

    scope = FeatureScope.MACRO
    role = FeatureRole.RISK
    source = "cftc_cot"
    default_frequency = "weekly"
    default_availability_lag_minutes = 0
    default_id_col = "contract_code"

    def __init__(
        self,
        *,
        report_type: ReportType = "legacy",
        contract_codes: Sequence[str] | None = None,
        contract_to_ticker: Mapping[str, str] | None = None,
        limit: int = 5000,
        rate_limit_seconds: float = 0.2,
        **kwargs: object,
    ) -> None:
        if report_type not in _CFTC_SPECS:
            raise ValueError(
                f"Unsupported report_type {report_type!r}. Choose from {tuple(_CFTC_SPECS)}."
            )
        super().__init__(rate_limit_seconds=rate_limit_seconds, **kwargs)  # type: ignore[arg-type]
        self.report_type: ReportType = report_type
        self.contract_codes = (
            tuple(str(c).strip() for c in contract_codes if str(c).strip())
            if contract_codes is not None
            else ()
        )
        self.contract_to_ticker = (
            {
                str(k).strip(): str(v).strip().upper()
                for k, v in contract_to_ticker.items()
            }
            if contract_to_ticker is not None
            else None
        )
        self.limit = max(1, int(limit))
        if self.contract_to_ticker:
            self.scope = FeatureScope.ASSET

    def value_columns(self, df: pd.DataFrame) -> tuple[str, ...]:
        return _VALUE_COLS

    def fetch_raw(
        self,
        start: dt.datetime,
        end: dt.datetime,
        *,
        tickers: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        spec = _CFTC_SPECS[self.report_type]
        start_str = start.date().isoformat()
        end_str = end.date().isoformat()

        where_clauses = [
            f"report_date_as_yyyy_mm_dd >= '{start_str}'",
            f"report_date_as_yyyy_mm_dd <= '{end_str}'",
        ]
        codes = list(self.contract_codes)
        if not codes and self.contract_to_ticker and tickers:
            t_set = {t.upper() for t in tickers}
            codes = [c for c, tkr in self.contract_to_ticker.items() if tkr in t_set]
        if codes:
            quoted = ", ".join(f"'{c}'" for c in codes)
            where_clauses.append(f"cftc_contract_market_code in ({quoted})")

        payload = self._get_json(
            spec["url"],
            params={
                "$where": " AND ".join(where_clauses),
                "$order": "report_date_as_yyyy_mm_dd ASC",
                "$limit": self.limit,
            },
        )
        base_cols = [
            "observation_date",
            "release_timestamp",
            "contract_code",
            "market_name",
            *_VALUE_COLS,
        ]
        if self.contract_to_ticker:
            base_cols.append("ticker")

        if not isinstance(payload, list) or not payload:
            return pd.DataFrame(columns=base_cols)

        records: list[dict[str, object]] = []
        for row in payload:
            raw_date = row.get("report_date_as_yyyy_mm_dd")
            if not raw_date:
                continue
            obs_ts = pd.Timestamp(str(raw_date)[:10], tz="UTC")
            rel_ts = cftc_release_et_utc(obs_ts)
            code = str(row.get("cftc_contract_market_code", "")).strip()
            rec: dict[str, object] = {
                "observation_date": obs_ts,
                "release_timestamp": rel_ts,
                "contract_code": code,
                "market_name": str(row.get("market_and_exchange_names", "")).strip(),
                "noncomm_long": float(row.get(spec["noncomm_long"], 0.0) or 0.0),
                "noncomm_short": float(row.get(spec["noncomm_short"], 0.0) or 0.0),
                "comm_long": float(row.get(spec["comm_long"], 0.0) or 0.0),
                "comm_short": float(row.get(spec["comm_short"], 0.0) or 0.0),
                "open_interest": float(row.get(spec["open_interest"], 0.0) or 0.0),
            }
            if self.contract_to_ticker is not None:
                mapped_ticker = self.contract_to_ticker.get(code)
                if mapped_ticker is None:
                    continue
                rec["ticker"] = mapped_ticker
            records.append(rec)

        if not records:
            return pd.DataFrame(columns=base_cols)

        return pd.DataFrame(records, columns=base_cols)


__all__ = ["CFTCCOTClient", "ReportType"]
