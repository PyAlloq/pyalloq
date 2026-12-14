"""Bitemporal exogenous dataset contract for zero-lookahead ingestion across workspace boundaries."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pandas as pd

from .features import FeatureRole, FeatureScope


def _to_utc_series(series: pd.Series, col_name: str, *, allow_null: bool) -> pd.Series:
    """Parse a Series of timestamps into timezone-aware UTC timestamps."""
    parsed = pd.to_datetime(series, utc=True, errors="raise")
    if not allow_null and parsed.isna().any():
        raise ValueError(
            f"ExogenousDataset column '{col_name}' contains null timestamps."
        )
    return parsed


@dataclass(frozen=True)
class ExogenousDataset:
    """Bitemporal tabular exogenous data contract bridging connectors and feature aligners.

    Every row carries both ``observation_date`` (economic/event period) and
    ``release_timestamp`` (UTC timestamp when the value became publicly observable).
    Supports ``FeatureScope.ASSET`` (requires ``ticker_col``) and ``FeatureScope.MACRO``.
    ``FeatureScope.RELATIONAL`` is intentionally deferred until relational graph
    connectors are introduced.
    """

    data: pd.DataFrame
    value_cols: tuple[str, ...]
    scope: FeatureScope = FeatureScope.MACRO
    role: FeatureRole = FeatureRole.CONTEXT
    source: str = "external"
    frequency: str = "irregular"
    obs_date_col: str = "observation_date"
    release_col: str = "release_timestamp"
    ticker_col: str | None = None
    availability_lag_minutes: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.scope == FeatureScope.RELATIONAL:
            raise ValueError(
                "FeatureScope.RELATIONAL is deferred for ExogenousDataset until "
                "relational graph connectors are introduced."
            )
        if not self.value_cols:
            raise ValueError("ExogenousDataset requires at least one value column.")
        if int(self.availability_lag_minutes) < 0:
            raise ValueError("availability_lag_minutes must be >= 0.")

        df = self.data.copy()
        val_cols = tuple(str(c) for c in self.value_cols)

        required = {self.obs_date_col, self.release_col, *val_cols}
        if self.scope == FeatureScope.ASSET:
            if not self.ticker_col:
                raise ValueError(
                    "ExogenousDataset with FeatureScope.ASSET requires `ticker_col`."
                )
            required.add(self.ticker_col)
        elif self.ticker_col is not None:
            required.add(self.ticker_col)

        missing = required - set(df.columns)
        if missing:
            raise ValueError(
                f"ExogenousDataset.data is missing required columns: {sorted(missing)}"
            )

        if not df.empty:
            df[self.obs_date_col] = _to_utc_series(
                df[self.obs_date_col], self.obs_date_col, allow_null=False
            )
            df[self.release_col] = _to_utc_series(
                df[self.release_col], self.release_col, allow_null=False
            )
        else:
            df[self.obs_date_col] = pd.to_datetime(df[self.obs_date_col], utc=True)
            df[self.release_col] = pd.to_datetime(df[self.release_col], utc=True)

        object.__setattr__(self, "data", df)
        object.__setattr__(self, "value_cols", val_cols)
        object.__setattr__(
            self, "availability_lag_minutes", int(self.availability_lag_minutes)
        )
        object.__setattr__(self, "metadata", dict(self.metadata))

    def validate(self) -> None:
        """Re-verify structural and timestamp invariants."""
        self.__post_init__()

    def filter_as_of(self, as_of: pd.Timestamp | str) -> ExogenousDataset:
        """Return a copy containing only rows observable at or before ``as_of`` (UTC)."""
        cutoff = pd.Timestamp(as_of)
        if pd.isna(cutoff):
            raise ValueError(f"Invalid as_of timestamp: {as_of!r}")
        if cutoff.tzinfo is None:
            cutoff = cutoff.tz_localize("UTC")
        else:
            cutoff = cutoff.tz_convert("UTC")

        lag = pd.Timedelta(minutes=self.availability_lag_minutes)
        if self.data.empty:
            return replace(self, data=self.data.copy())
        eff_release = self.data[self.release_col] + lag
        filtered = self.data.loc[eff_release <= cutoff].reset_index(drop=True)
        return replace(self, data=filtered)

    def to_csv(self, path: str | Path) -> Path:
        """Write the bitemporal DataFrame to CSV."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.data.to_csv(out_path, index=False)
        return out_path

    def to_parquet(self, path: str | Path) -> Path:
        """Write the dataset with embedded contract metadata to Parquet (requires ``pyarrow``)."""
        try:
            import pyarrow as pa  # type: ignore[import-not-found]
            import pyarrow.parquet as pq  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "ExogenousDataset.to_parquet requires optional dependency 'pyarrow'."
            ) from exc

        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pandas(self.data, preserve_index=False)
        meta_payload = {
            "value_cols": list(self.value_cols),
            "scope": self.scope.value,
            "role": self.role.value,
            "source": self.source,
            "frequency": self.frequency,
            "obs_date_col": self.obs_date_col,
            "release_col": self.release_col,
            "ticker_col": self.ticker_col,
            "availability_lag_minutes": self.availability_lag_minutes,
            "metadata": self.metadata,
        }
        existing_meta = dict(table.schema.metadata or {})
        existing_meta[b"pyalloq_exogenous_meta"] = json.dumps(meta_payload).encode(
            "utf-8"
        )
        table = table.replace_schema_metadata(existing_meta)
        pq.write_table(table, out_path)
        return out_path

    @classmethod
    def from_parquet(cls, path: str | Path) -> ExogenousDataset:
        """Load an ``ExogenousDataset`` written via :meth:`to_parquet` (requires ``pyarrow``)."""
        try:
            import pyarrow.parquet as pq  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "ExogenousDataset.from_parquet requires optional dependency 'pyarrow'."
            ) from exc

        table = pq.read_table(Path(path))
        schema_meta = table.schema.metadata or {}
        raw_meta = schema_meta.get(b"pyalloq_exogenous_meta")
        if raw_meta is None:
            raise ValueError(
                f"Parquet file '{path}' does not contain 'pyalloq_exogenous_meta' metadata."
            )
        meta = json.loads(raw_meta.decode("utf-8"))
        df = table.to_pandas()
        return cls(
            data=df,
            value_cols=tuple(meta["value_cols"]),
            scope=FeatureScope(meta["scope"]),
            role=FeatureRole(meta["role"]),
            source=meta["source"],
            frequency=meta["frequency"],
            obs_date_col=meta["obs_date_col"],
            release_col=meta["release_col"],
            ticker_col=meta["ticker_col"],
            availability_lag_minutes=int(meta["availability_lag_minutes"]),
            metadata=meta.get("metadata", {}),
        )


__all__ = ["ExogenousDataset"]
