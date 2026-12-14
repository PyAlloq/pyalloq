"""SEC EDGAR XBRL companyfacts connector for point-in-time shares outstanding."""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd
from pyalloq_core.features import FeatureRole, FeatureScope

from pyalloq_data_connector.exogenous_base import NY_TZ, BaseExogenousClient

_SEC_COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
_SEC_COMPANY_FACTS_URL_TMPL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
_DEFAULT_SEC_USER_AGENT = "PyAlloqResearch contact@alloq-alpha.com"


def _format_cik(raw_cik: str | int) -> str:
    digits = "".join(ch for ch in str(raw_cik) if ch.isdigit())
    if not digits:
        raise ValueError(f"Invalid CIK value: {raw_cik!r}")
    return digits.zfill(10)


def _extract_shares_entries(payload: Any) -> list[dict[str, Any]]:
    if not isinstance(payload, dict):
        return []
    facts = payload.get("facts", {})
    if not isinstance(facts, dict):
        return []

    for namespace, tag in (
        ("dei", "EntityCommonStockSharesOutstanding"),
        ("us-gaap", "CommonStockSharesOutstanding"),
    ):
        ns_dict = facts.get(namespace, {})
        if not isinstance(ns_dict, dict):
            continue
        tag_dict = ns_dict.get(tag, {})
        if not isinstance(tag_dict, dict):
            continue
        units = tag_dict.get("units", {})
        if isinstance(units, dict) and isinstance(units.get("shares"), list):
            return list(units["shares"])
    return []


class EDGARSharesOutstandingClient(BaseExogenousClient):
    """Zero-key point-in-time shares outstanding client backed by SEC EDGAR XBRL.

    Fetches ``companyfacts`` JSON from ``data.sec.gov`` and extracts
    ``dei:EntityCommonStockSharesOutstanding`` (falling back to
    ``us-gaap:CommonStockSharesOutstanding``), preserving both the fiscal period
    ``end`` (``observation_date``) and SEC filing date ``filed`` (stamped at 17:30 ET
    UTC as ``release_timestamp``) so downstream market-cap calculations remain
    strictly free of lookahead bias.
    """

    scope = FeatureScope.ASSET
    role = FeatureRole.CONTEXT
    source = "sec_edgar_companyfacts"
    default_frequency = "quarterly"
    default_availability_lag_minutes = 0

    def __init__(
        self,
        *,
        ticker_to_cik: Mapping[str, str | int] | None = None,
        user_agent: str = _DEFAULT_SEC_USER_AGENT,
        rate_limit_seconds: float = 0.15,
        **kwargs: object,
    ) -> None:
        if not user_agent or not user_agent.strip():
            raise ValueError("SEC EDGAR requires a non-empty User-Agent header.")
        super().__init__(
            user_agent=user_agent.strip(),
            rate_limit_seconds=rate_limit_seconds,
            **kwargs,  # type: ignore[arg-type]
        )
        self._ticker_to_cik: dict[str, str] = (
            {str(k).strip().upper(): _format_cik(v) for k, v in ticker_to_cik.items()}
            if ticker_to_cik is not None
            else {}
        )
        self._sec_map_loaded = False

    def _ensure_cik_map(self, tickers: Sequence[str]) -> None:
        missing = [t for t in tickers if t.upper() not in self._ticker_to_cik]
        if not missing or self._sec_map_loaded:
            return
        payload = self._get_json(_SEC_COMPANY_TICKERS_URL)
        if isinstance(payload, dict):
            for entry in payload.values():
                if not isinstance(entry, dict):
                    continue
                tkr = str(entry.get("ticker", "")).strip().upper()
                cik_str = entry.get("cik_str")
                if tkr and cik_str is not None and tkr not in self._ticker_to_cik:
                    self._ticker_to_cik[tkr] = _format_cik(cik_str)
        self._sec_map_loaded = True

    def value_columns(self, df: pd.DataFrame) -> tuple[str, ...]:
        return ("shares_outstanding",)

    def fetch_raw(
        self,
        start: dt.datetime,
        end: dt.datetime,
        *,
        tickers: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        cols = ["observation_date", "release_timestamp", "ticker", "shares_outstanding"]
        if not tickers:
            raise ValueError(
                "EDGARSharesOutstandingClient.fetch requires a non-empty `tickers` list."
            )

        norm_tickers = [str(t).strip().upper() for t in tickers if str(t).strip()]
        self._ensure_cik_map(norm_tickers)

        records: list[dict[str, object]] = []
        for tkr in norm_tickers:
            cik = self._ticker_to_cik.get(tkr)
            if not cik:
                continue
            payload = self._get_json(_SEC_COMPANY_FACTS_URL_TMPL.format(cik=cik))
            entries = _extract_shares_entries(payload)
            for item in entries:
                end_raw = item.get("end")
                filed_raw = item.get("filed")
                val_raw = item.get("val")
                if not end_raw or not filed_raw or val_raw is None:
                    continue
                obs_ts = pd.Timestamp(str(end_raw)[:10], tz="UTC")
                filed_date = pd.Timestamp(str(filed_raw)[:10]).date()
                rel_local = dt.datetime(
                    filed_date.year,
                    filed_date.month,
                    filed_date.day,
                    17,
                    30,
                    tzinfo=NY_TZ,
                )
                rel_ts = pd.Timestamp(rel_local.astimezone(dt.UTC))
                records.append(
                    {
                        "observation_date": obs_ts,
                        "release_timestamp": rel_ts,
                        "ticker": tkr,
                        "shares_outstanding": float(val_raw),
                    }
                )

        if not records:
            return pd.DataFrame(columns=cols)

        df = pd.DataFrame(records, columns=cols)
        df = (
            df.sort_values(["ticker", "release_timestamp", "observation_date"])
            .drop_duplicates(
                subset=["ticker", "observation_date", "release_timestamp"],
                keep="last",
            )
            .reset_index(drop=True)
        )
        return df


__all__ = ["EDGARSharesOutstandingClient"]
