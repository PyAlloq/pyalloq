"""FINRA Reg SHO daily short-volume (public) and ATS weekly dark-pool (OAuth) clients."""

from __future__ import annotations

import datetime as dt
import io
import os
from collections.abc import Sequence
from typing import Literal

import pandas as pd
import requests

from pyalloq_data_connector.exogenous_base import NY_TZ, is_us_federal_holiday
from pyalloq_data_connector.microstructure.base import BaseMicrostructureClient

_FINRA_REGSHO_URL_TMPL = "https://cdn.finra.org/equity/regsho/daily/CNMSshvol{ymd}.txt"
_FINRA_OAUTH_URL = (
    "https://ews.fip.finra.org/fip/rest/ews/oauth2/access_token"
    "?grant_type=client_credentials"
)
_FINRA_ATS_URL = "https://api.finra.org/data/group/otcMarket/name/weeklySummary"


class FINRARegSHOClient(BaseMicrostructureClient):
    """Zero-auth client for FINRA daily Reg SHO consolidated short-sale volume files.

    Fetches public pipe-delimited daily files from ``cdn.finra.org/equity/regsho/daily``,
    computes ``short_volume_ratio = ShortVolume / TotalVolume``, and stamps
    ``release_timestamp`` at 18:30 America/New_York UTC on each trading date.
    """

    source = "finra_regsho"
    default_frequency = "daily"
    default_availability_lag_minutes = 0

    def __init__(self, *, rate_limit_seconds: float = 0.1, **kwargs: object) -> None:
        super().__init__(rate_limit_seconds=rate_limit_seconds, **kwargs)  # type: ignore[arg-type]

    def value_columns(self, df: pd.DataFrame) -> tuple[str, ...]:
        return ("short_volume_ratio", "short_volume", "total_volume")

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
            "short_volume_ratio",
            "short_volume",
            "total_volume",
        ]
        ticker_filter = {t.upper() for t in tickers} if tickers else None
        records: list[dict[str, object]] = []

        cur = start.date()
        end_d = end.date()
        while cur <= end_d:
            if cur.weekday() < 5 and not is_us_federal_holiday(
                cur, include_good_friday=True
            ):
                ymd = cur.strftime("%Y%m%d")
                url = _FINRA_REGSHO_URL_TMPL.format(ymd=ymd)
                try:
                    text = self._get_text(url)
                except requests.HTTPError as exc:
                    if exc.response is not None and exc.response.status_code == 404:
                        cur += dt.timedelta(days=1)
                        continue
                    raise
                if text.strip():
                    day_df = pd.read_csv(io.StringIO(text), sep="|")
                    if {"Symbol", "ShortVolume", "TotalVolume"}.issubset(
                        day_df.columns
                    ):
                        day_df = day_df.dropna(subset=["Symbol", "TotalVolume"])
                        day_df["Symbol"] = (
                            day_df["Symbol"].astype(str).str.strip().str.upper()
                        )
                        if ticker_filter is not None:
                            day_df = day_df[day_df["Symbol"].isin(ticker_filter)]
                        obs_ts = pd.Timestamp(cur.isoformat(), tz="UTC")
                        rel_ts = pd.Timestamp(
                            dt.datetime(
                                cur.year, cur.month, cur.day, 18, 30, tzinfo=NY_TZ
                            ).astimezone(dt.UTC)
                        )
                        for _, row in day_df.iterrows():
                            tot_v = float(row["TotalVolume"])
                            short_v = float(row["ShortVolume"])
                            if tot_v <= 0.0:
                                continue
                            records.append(
                                {
                                    "observation_date": obs_ts,
                                    "release_timestamp": rel_ts,
                                    "ticker": str(row["Symbol"]),
                                    "short_volume_ratio": short_v / tot_v,
                                    "short_volume": short_v,
                                    "total_volume": tot_v,
                                }
                            )
            cur += dt.timedelta(days=1)

        if not records:
            return pd.DataFrame(columns=cols)
        return pd.DataFrame(records, columns=cols)


class FINRAATSClient(BaseMicrostructureClient):
    """OAuth-authenticated client for FINRA OTC Transparency Weekly ATS Summary.

    Requires free FINRA API Developer credentials (``access_token`` OR
    ``client_id`` + ``client_secret``, also read from ``FINRA_ACCESS_TOKEN``,
    ``FINRA_CLIENT_ID``, ``FINRA_CLIENT_SECRET``).

    Enforces FINRA's statutory publication delay:
    - ``tier="T1"`` (NMS Tier 1): ``week_end + 14 days`` at 16:00 ET UTC
    - ``tier="T2"`` (NMS Tier 2 / OTC): ``week_end + 28 days`` at 16:00 ET UTC
    """

    source = "finra_ats"
    default_frequency = "weekly"
    default_availability_lag_minutes = 0

    def __init__(
        self,
        *,
        tier: Literal["T1", "T2"] = "T1",
        client_id: str | None = None,
        client_secret: str | None = None,
        access_token: str | None = None,
        limit: int = 5000,
        rate_limit_seconds: float = 0.2,
        **kwargs: object,
    ) -> None:
        if tier not in ("T1", "T2"):
            raise ValueError("FINRAATSClient `tier` must be 'T1' or 'T2'.")
        super().__init__(rate_limit_seconds=rate_limit_seconds, **kwargs)  # type: ignore[arg-type]
        self.tier: Literal["T1", "T2"] = tier
        self.client_id = client_id or os.environ.get("FINRA_CLIENT_ID")
        self.client_secret = client_secret or os.environ.get("FINRA_CLIENT_SECRET")
        self._access_token = access_token or os.environ.get("FINRA_ACCESS_TOKEN")
        self.limit = max(1, int(limit))

    def _ensure_token(self) -> str:
        if self._access_token:
            return self._access_token
        if not self.client_id or not self.client_secret:
            raise ValueError(
                "FINRAATSClient requires `access_token` or (`client_id`, `client_secret`) "
                "from developer.finra.org."
            )
        self._throttle()
        requester = self.session if self.session is not None else requests
        resp = requester.post(
            _FINRA_OAUTH_URL,
            auth=(self.client_id, self.client_secret),
            timeout=self.timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        token = payload.get("access_token") if isinstance(payload, dict) else None
        if not token:
            raise ValueError("FINRA OAuth endpoint did not return an access_token.")
        self._access_token = str(token)
        return self._access_token

    def value_columns(self, df: pd.DataFrame) -> tuple[str, ...]:
        return ("ats_volume", "total_otc_volume", "dark_pool_ratio")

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
            "ats_volume",
            "total_otc_volume",
            "dark_pool_ratio",
        ]
        token = self._ensure_token()
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        compare_filters: list[dict[str, object]] = [
            {
                "fieldName": "weekStartDate",
                "fieldValue": start.date().isoformat(),
                "compareType": "GREATER_OR_EQUAL",
            },
            {
                "fieldName": "weekStartDate",
                "fieldValue": end.date().isoformat(),
                "compareType": "LESSER_OR_EQUAL",
            },
            {
                "fieldName": "tierIdentifier",
                "fieldValue": self.tier,
                "compareType": "EQUAL",
            },
        ]
        if tickers:
            compare_filters.append(
                {
                    "fieldName": "issueSymbolIdentifier",
                    "fieldValue": ",".join(t.upper() for t in tickers),
                    "compareType": "IN",
                }
            )

        self._throttle()
        requester = self.session if self.session is not None else requests
        resp = requester.post(
            _FINRA_ATS_URL,
            json={"compareFilters": compare_filters, "limit": self.limit},
            headers=headers,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, list) or not payload:
            return pd.DataFrame(columns=cols)

        lag_days = 14 if self.tier == "T1" else 28
        grouped_rows: dict[tuple[pd.Timestamp, str], dict[str, float]] = {}
        for item in payload:
            sym = str(item.get("issueSymbolIdentifier", "")).strip().upper()
            wk_raw = item.get("weekStartDate") or item.get("lastUpdateDate")
            if not sym or not wk_raw:
                continue
            wk_start = pd.Timestamp(str(wk_raw)[:10], tz="UTC")
            # Friday of the trading week (weekStartDate is Monday -> +4 days)
            wk_end = wk_start + pd.Timedelta(days=4)
            shares = float(item.get("totalWeeklyShareQuantity", 0.0) or 0.0)
            summary_type = str(item.get("summaryTypeCode", "ATS")).upper()

            key = (wk_end, sym)
            bucket = grouped_rows.setdefault(
                key, {"ats_volume": 0.0, "non_ats_volume": 0.0}
            )
            if "NON" in summary_type or "OTC" in summary_type:
                bucket["non_ats_volume"] += shares
            else:
                bucket["ats_volume"] += shares

        records: list[dict[str, object]] = []
        for (wk_end, sym), counts in sorted(grouped_rows.items()):
            ats_v = counts["ats_volume"]
            tot_v = ats_v + counts["non_ats_volume"]
            rel_d = (wk_end + pd.Timedelta(days=lag_days)).date()
            rel_ts = pd.Timestamp(
                dt.datetime(
                    rel_d.year, rel_d.month, rel_d.day, 16, 0, tzinfo=NY_TZ
                ).astimezone(dt.UTC)
            )
            records.append(
                {
                    "observation_date": wk_end,
                    "release_timestamp": rel_ts,
                    "ticker": sym,
                    "ats_volume": ats_v,
                    "total_otc_volume": tot_v,
                    "dark_pool_ratio": (ats_v / tot_v) if tot_v > 1e-12 else 0.0,
                }
            )
        return pd.DataFrame(records, columns=cols)


__all__ = ["FINRAATSClient", "FINRARegSHOClient"]
