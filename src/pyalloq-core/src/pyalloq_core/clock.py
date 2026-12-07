"""Point-in-time decision clock shared across PyAlloq packages."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from zoneinfo import ZoneInfo

import pandas as pd


@dataclass(frozen=True, slots=True)
class DecisionClock:
    """Explicit point-in-time decision clock eliminating daily/intraday ambiguity.

    For intraday timestamps (timestamps with a non-zero time-of-day component),
    the bar timestamp itself (normalized to UTC) is used. For date-only or
    midnight timestamps, ``market_close`` in ``tz`` is applied before converting
    to UTC.

    A document or record is visible at ``decision_ts`` iff:
        ``published_at_utc + availability_lag <= decision_ts_utc``.
    """

    market_close: str = "16:00"
    tz: str = "America/New_York"
    availability_lag_minutes: int = 0
    assume_naive_tz: str | None = "UTC"

    def __post_init__(self) -> None:
        parts = self.market_close.split(":")
        if len(parts) != 2:
            raise ValueError("market_close must be formatted as 'HH:MM'.")
        hour, minute = int(parts[0]), int(parts[1])
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            raise ValueError("market_close hour/minute out of range.")
        if self.availability_lag_minutes < 0:
            raise ValueError("availability_lag_minutes must be non-negative.")
        ZoneInfo(self.tz)
        if self.assume_naive_tz is not None:
            ZoneInfo(self.assume_naive_tz)

    @property
    def availability_lag(self) -> dt.timedelta:
        """Return availability lag as a ``datetime.timedelta``."""
        return dt.timedelta(minutes=self.availability_lag_minutes)

    def normalize_timestamp(self, ts: pd.Timestamp | dt.datetime | str) -> dt.datetime:
        """Normalize an arbitrary timestamp to timezone-aware UTC ``datetime``."""
        parsed = pd.Timestamp(ts)
        if pd.isna(parsed):
            raise ValueError("Timestamp cannot be NaT/NaN.")
        py_dt = parsed.to_pydatetime()
        if py_dt.tzinfo is None:
            if self.assume_naive_tz is None:
                raise ValueError(
                    "Naive timestamp encountered with assume_naive_tz=None."
                )
            py_dt = py_dt.replace(tzinfo=ZoneInfo(self.assume_naive_tz))
        return py_dt.astimezone(dt.UTC)

    def resolve_decision_time(
        self, bar_ts: pd.Timestamp | dt.datetime | str
    ) -> dt.datetime:
        """Resolve a market bar timestamp into an unambiguous UTC decision cutoff."""
        parsed = pd.Timestamp(bar_ts)
        if pd.isna(parsed):
            raise ValueError("Decision timestamp cannot be NaT/NaN.")
        py_dt = parsed.to_pydatetime()
        is_midnight = (
            py_dt.hour == 0
            and py_dt.minute == 0
            and py_dt.second == 0
            and py_dt.microsecond == 0
        )
        if is_midnight:
            hour_s, min_s = self.market_close.split(":")
            market_tz = ZoneInfo(self.tz)
            local_close = dt.datetime(
                py_dt.year,
                py_dt.month,
                py_dt.day,
                int(hour_s),
                int(min_s),
                tzinfo=market_tz,
            )
            return local_close.astimezone(dt.UTC)
        return self.normalize_timestamp(py_dt)

    def is_visible(
        self,
        published_at: pd.Timestamp | dt.datetime | str,
        decision_ts: dt.datetime,
    ) -> bool:
        """Return True iff publication timestamp + availability lag <= decision_ts."""
        pub_utc = self.normalize_timestamp(published_at)
        dec_utc = self.normalize_timestamp(decision_ts)
        return (pub_utc + self.availability_lag) <= dec_utc


__all__ = ["DecisionClock"]
