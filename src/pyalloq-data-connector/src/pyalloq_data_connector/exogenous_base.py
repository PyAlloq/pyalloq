"""Abstract base class and US calendar release-time helpers for exogenous feeds."""

from __future__ import annotations

import datetime as dt
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from pyalloq_core.exogenous import ExogenousDataset
from pyalloq_core.features import FeatureRole, FeatureScope

from pyalloq_data_connector.documents.base import normalize_utc_datetime
from pyalloq_data_connector.mappers import BaseEntityMapper

NY_TZ = ZoneInfo("America/New_York")


def _observed_date(d: dt.date) -> dt.date:
    """Apply US federal holiday weekend-observation rule (Sat -> Fri, Sun -> Mon)."""
    if d.weekday() == 5:
        return d - dt.timedelta(days=1)
    if d.weekday() == 6:
        return d + dt.timedelta(days=1)
    return d


def _nth_weekday_of_month(year: int, month: int, weekday: int, n: int) -> dt.date:
    """Return the n-th (1-indexed) occurrence of ``weekday`` (0=Mon) in ``year-month``."""
    first = dt.date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + dt.timedelta(days=offset + 7 * (n - 1))


def _last_weekday_of_month(year: int, month: int, weekday: int) -> dt.date:
    """Return the last occurrence of ``weekday`` (0=Mon) in ``year-month``."""
    next_month = dt.date(year + 1, 1, 1) if month == 12 else dt.date(year, month + 1, 1)
    last_day = next_month - dt.timedelta(days=1)
    offset = (last_day.weekday() - weekday) % 7
    return last_day - dt.timedelta(days=offset)


def _easter_sunday(year: int) -> dt.date:
    """Anonymous Gregorian algorithm for Western Easter Sunday."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month = (h + ell - 7 * m + 114) // 31
    day = ((h + ell - 7 * m + 114) % 31) + 1
    return dt.date(year, month, day)


def is_us_federal_holiday(
    d: dt.date,
    *,
    include_good_friday: bool = False,
) -> bool:
    """Return True if ``d`` is a US federal holiday (and optionally Good Friday)."""
    years_to_check = (d.year - 1, d.year, d.year + 1)
    holidays: set[dt.date] = set()
    for yr in years_to_check:
        holidays.add(_observed_date(dt.date(yr, 1, 1)))  # New Year's Day
        holidays.add(_nth_weekday_of_month(yr, 1, 0, 3))  # MLK Day
        holidays.add(_nth_weekday_of_month(yr, 2, 0, 3))  # Presidents' Day
        holidays.add(_last_weekday_of_month(yr, 5, 0))  # Memorial Day
        if yr >= 2021:
            holidays.add(_observed_date(dt.date(yr, 6, 19)))  # Juneteenth
        holidays.add(_observed_date(dt.date(yr, 7, 4)))  # Independence Day
        holidays.add(_nth_weekday_of_month(yr, 9, 0, 1))  # Labor Day
        holidays.add(_nth_weekday_of_month(yr, 10, 0, 2))  # Columbus Day
        holidays.add(_observed_date(dt.date(yr, 11, 11)))  # Veterans Day
        holidays.add(_nth_weekday_of_month(yr, 11, 3, 4))  # Thanksgiving
        holidays.add(_observed_date(dt.date(yr, 12, 25)))  # Christmas Day
        if include_good_friday:
            holidays.add(_easter_sunday(yr) - dt.timedelta(days=2))
    return d in holidays


def _to_date(value: dt.date | dt.datetime | pd.Timestamp | str) -> dt.date:
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError(f"Invalid date value: {value!r}")
    return ts.date()


def next_us_business_day_et_utc(
    obs_date: dt.date | dt.datetime | pd.Timestamp | str,
    *,
    hour: int = 8,
    minute: int = 0,
    include_good_friday: bool = True,
) -> pd.Timestamp:
    """Advance ``obs_date`` to the next US business day and stamp ``hour:minute`` ET in UTC."""
    d = _to_date(obs_date) + dt.timedelta(days=1)
    while d.weekday() >= 5 or is_us_federal_holiday(
        d, include_good_friday=include_good_friday
    ):
        d += dt.timedelta(days=1)
    local_dt = dt.datetime(d.year, d.month, d.day, hour, minute, tzinfo=NY_TZ)
    return pd.Timestamp(local_dt.astimezone(dt.UTC))


def cftc_release_et_utc(
    obs_date: dt.date | dt.datetime | pd.Timestamp | str,
) -> pd.Timestamp:
    """Map CFTC COT report date to Friday 15:30 ET UTC, shifting on federal/Good Friday holidays."""
    d = _to_date(obs_date)
    days_to_fri = (4 - d.weekday()) % 7
    if days_to_fri == 0 and d.weekday() != 4:
        days_to_fri = 7
    rel_date = d + dt.timedelta(days=days_to_fri)
    while rel_date.weekday() >= 5 or is_us_federal_holiday(
        rel_date, include_good_friday=True
    ):
        rel_date += dt.timedelta(days=1)
    local_dt = dt.datetime(
        rel_date.year, rel_date.month, rel_date.day, 15, 30, tzinfo=NY_TZ
    )
    return pd.Timestamp(local_dt.astimezone(dt.UTC))


class BaseExogenousClient(ABC):
    """Abstract base class for bitemporal exogenous and alternative data connectors."""

    scope: FeatureScope = FeatureScope.MACRO
    role: FeatureRole = FeatureRole.CONTEXT
    source: str = "external"
    default_frequency: str = "daily"
    default_availability_lag_minutes: int = 0
    default_id_col: str | None = None

    def __init__(
        self,
        *,
        api_key: str | None = None,
        rate_limit_seconds: float = 0.0,
        session: requests.Session | None = None,
        strict_timestamps: bool = True,
        user_agent: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.api_key = api_key
        self.rate_limit_seconds = max(0.0, float(rate_limit_seconds))
        self.session = session
        self.strict_timestamps = bool(strict_timestamps)
        self.user_agent = user_agent
        self.timeout = float(timeout)
        self._last_request_monotonic: float = 0.0

    def _throttle(self) -> None:
        """Sleep if needed to respect provider rate limits."""
        if self.rate_limit_seconds <= 0.0:
            return
        elapsed = time.monotonic() - self._last_request_monotonic
        if elapsed < self.rate_limit_seconds:
            time.sleep(self.rate_limit_seconds - elapsed)
        self._last_request_monotonic = time.monotonic()

    def _request_headers(
        self, extra_headers: Mapping[str, str] | None = None
    ) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.user_agent:
            headers["User-Agent"] = self.user_agent
        if extra_headers:
            headers.update(extra_headers)
        return headers

    def _get_json(
        self,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> Any:
        self._throttle()
        requester = self.session if self.session is not None else requests
        resp = requester.get(
            url,
            params=dict(params) if params is not None else None,
            headers=self._request_headers(headers),
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def _get_text(
        self,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> str:
        self._throttle()
        requester = self.session if self.session is not None else requests
        resp = requester.get(
            url,
            params=dict(params) if params is not None else None,
            headers=self._request_headers(headers),
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return str(resp.text)

    @abstractmethod
    def fetch_raw(
        self,
        start: dt.datetime,
        end: dt.datetime,
        *,
        tickers: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Fetch raw bitemporal records covering ``[start, end]`` UTC."""
        ...

    @abstractmethod
    def value_columns(self, df: pd.DataFrame) -> tuple[str, ...]:
        """Return the value column names produced in ``df``."""
        ...

    def fetch(
        self,
        start: dt.datetime | pd.Timestamp | str,
        end: dt.datetime | pd.Timestamp | str,
        *,
        tickers: Sequence[str] | None = None,
        entity_mapper: BaseEntityMapper | None = None,
        mapper_id_col: str | None = None,
    ) -> ExogenousDataset:
        """Fetch, optionally map entities, UTC-filter, and return an :class:`ExogenousDataset`."""
        start_utc = normalize_utc_datetime(start)
        end_utc = normalize_utc_datetime(end)
        if end_utc < start_utc:
            raise ValueError("end timestamp must be >= start timestamp.")

        norm_tickers = (
            [t.strip().upper() for t in tickers if t.strip()]
            if tickers is not None
            else None
        )
        raw_df = self.fetch_raw(start_utc, end_utc, tickers=norm_tickers).copy()

        if entity_mapper is not None:
            id_col = mapper_id_col or self.default_id_col or "ticker"
            raw_df = entity_mapper.resolve(
                raw_df,
                id_col=id_col,
                as_of_col="observation_date",
                out_col="ticker",
            )

        if not raw_df.empty:
            raw_df["observation_date"] = pd.to_datetime(
                raw_df["observation_date"], utc=True
            )
            raw_df["release_timestamp"] = pd.to_datetime(
                raw_df["release_timestamp"], utc=True
            )
            start_ts = pd.Timestamp(start_utc)
            end_ts = pd.Timestamp(end_utc)
            if end_ts.hour == 0 and end_ts.minute == 0 and end_ts.second == 0:
                end_ts = end_ts + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
            mask = (raw_df["observation_date"] >= start_ts) & (
                raw_df["observation_date"] <= end_ts
            )
            raw_df = raw_df.loc[mask].reset_index(drop=True)

        has_ticker = "ticker" in raw_df.columns
        if self.scope == FeatureScope.ASSET or (
            entity_mapper is not None and has_ticker
        ):
            resolved_scope = FeatureScope.ASSET
            ticker_col: str | None = "ticker"
        else:
            resolved_scope = FeatureScope.MACRO
            ticker_col = None

        if ticker_col is not None and norm_tickers and not raw_df.empty:
            raw_df["ticker"] = raw_df["ticker"].astype(str).str.upper()
            raw_df = raw_df[raw_df["ticker"].isin(set(norm_tickers))].reset_index(
                drop=True
            )

        val_cols = self.value_columns(raw_df)
        return ExogenousDataset(
            data=raw_df,
            value_cols=val_cols,
            scope=resolved_scope,
            role=self.role,
            source=self.source,
            frequency=self.default_frequency,
            obs_date_col="observation_date",
            release_col="release_timestamp",
            ticker_col=ticker_col,
            availability_lag_minutes=self.default_availability_lag_minutes,
        )


__all__ = [
    "NY_TZ",
    "BaseExogenousClient",
    "cftc_release_et_utc",
    "is_us_federal_holiday",
    "next_us_business_day_et_utc",
]
