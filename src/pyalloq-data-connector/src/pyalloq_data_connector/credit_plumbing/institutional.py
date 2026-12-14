"""Institutional single-name credit / FINRA TRACE / Markit CDS file adapter."""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from pyalloq_core.features import FeatureRole, FeatureScope

from pyalloq_data_connector.exogenous_base import (
    BaseExogenousClient,
    next_us_business_day_et_utc,
)


class InstitutionalCreditAdapter(BaseExogenousClient):
    """Bitemporal adapter for institutional TRACE corporate bond or Markit CDS drops.

    Accepts a CSV/Parquet file path (``source_path``) or in-memory ``raw_df``,
    normalizes identifier, observation, and release columns, and pairs natively
    with :class:`OpenFIGIMapper` or :class:`TabularSecurityMasterMapper` via
    ``fetch(..., entity_mapper=...)``.
    """

    scope = FeatureScope.ASSET
    role = FeatureRole.RISK
    source = "institutional_credit"
    default_frequency = "daily"
    default_availability_lag_minutes = 0
    default_id_col = "entity_id"

    def __init__(
        self,
        *,
        source_path: str | Path | None = None,
        raw_df: pd.DataFrame | None = None,
        value_cols: Sequence[str] = ("credit_spread",),
        id_col: str = "ticker",
        obs_date_col: str = "observation_date",
        release_col: str = "release_timestamp",
        **kwargs: object,
    ) -> None:
        if source_path is None and raw_df is None:
            raise ValueError(
                "InstitutionalCreditAdapter requires either `source_path` or `raw_df`."
            )
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.source_path = Path(source_path) if source_path is not None else None
        self._raw_df = raw_df.copy() if raw_df is not None else None
        self._value_cols = tuple(str(c) for c in value_cols)
        self.id_col = str(id_col)
        self.obs_date_col = str(obs_date_col)
        self.release_col = str(release_col)
        self.default_id_col = self.id_col

    def value_columns(self, df: pd.DataFrame) -> tuple[str, ...]:
        return self._value_cols

    def _load_table(self) -> pd.DataFrame:
        if self._raw_df is not None:
            return self._raw_df.copy()
        assert self.source_path is not None
        if self.source_path.suffix.lower() in (".parquet", ".pq"):
            return pd.read_parquet(self.source_path)
        return pd.read_csv(self.source_path, dtype={self.id_col: str})

    def fetch_raw(
        self,
        start: dt.datetime,
        end: dt.datetime,
        *,
        tickers: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        df = self._load_table()
        if df.empty:
            cols = [
                "observation_date",
                "release_timestamp",
                self.id_col,
                *self._value_cols,
            ]
            return pd.DataFrame(columns=cols)

        if self.obs_date_col != "observation_date":
            df["observation_date"] = df[self.obs_date_col]
        if self.release_col in df.columns:
            if self.release_col != "release_timestamp":
                df["release_timestamp"] = df[self.release_col]
        else:
            df["release_timestamp"] = [
                next_us_business_day_et_utc(obs, hour=8, minute=0)
                for obs in df["observation_date"]
            ]

        keep_cols = ["observation_date", "release_timestamp"]
        if self.id_col in df.columns and self.id_col not in keep_cols:
            keep_cols.append(self.id_col)
        if "ticker" in df.columns and "ticker" not in keep_cols:
            keep_cols.append("ticker")
        for col in self._value_cols:
            if col not in df.columns:
                raise ValueError(
                    f"InstitutionalCreditAdapter input missing value column '{col}'."
                )
            keep_cols.append(col)
        return df[keep_cols]


__all__ = ["InstitutionalCreditAdapter"]
