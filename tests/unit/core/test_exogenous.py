"""Unit tests for ExogenousDataset bitemporal contract in pyalloq-core."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from pyalloq_core import ExogenousDataset, FeatureRole, FeatureScope


def _sample_macro_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "observation_date": ["2024-01-02", "2024-01-03"],
            "release_timestamp": ["2024-01-03T13:00:00Z", "2024-01-04T13:00:00Z"],
            "sofr_rate": [0.0531, 0.0532],
        }
    )


def test_exogenous_dataset_validation_and_filter_as_of(tmp_path: Path) -> None:
    ds = ExogenousDataset(
        data=_sample_macro_df(),
        value_cols=("sofr_rate",),
        scope=FeatureScope.MACRO,
        role=FeatureRole.REGIME,
        source="nyfed_markets",
        frequency="daily",
        availability_lag_minutes=60,
    )
    assert ds.data["observation_date"].dt.tz is not None
    assert ds.data["release_timestamp"].dt.tz is not None

    # 13:30Z is within the 60-minute lag after 13:00Z, so row 0 is NOT yet observable
    early = ds.filter_as_of("2024-01-03T13:30:00Z")
    assert len(early.data) == 0

    # At 14:00Z (13:00Z + 60m), row 0 becomes observable
    mid = ds.filter_as_of("2024-01-03T14:00:00Z")
    assert len(mid.data) == 1
    assert mid.data["sofr_rate"].iloc[0] == pytest.approx(0.0531)

    csv_path = ds.to_csv(tmp_path / "macro.csv")
    assert csv_path.exists()


def test_exogenous_dataset_rejects_invalid_contracts() -> None:
    df = _sample_macro_df()
    with pytest.raises(ValueError, match="RELATIONAL"):
        ExogenousDataset(
            data=df,
            value_cols=("sofr_rate",),
            scope=FeatureScope.RELATIONAL,
        )

    with pytest.raises(ValueError, match="ticker_col"):
        ExogenousDataset(
            data=df,
            value_cols=("sofr_rate",),
            scope=FeatureScope.ASSET,
        )

    with pytest.raises(ValueError, match="missing required columns"):
        ExogenousDataset(
            data=df.drop(columns=["release_timestamp"]),
            value_cols=("sofr_rate",),
            scope=FeatureScope.MACRO,
        )

    bad_rel = df.copy()
    bad_rel.loc[0, "release_timestamp"] = None
    with pytest.raises(ValueError, match="null timestamps"):
        ExogenousDataset(
            data=bad_rel,
            value_cols=("sofr_rate",),
            scope=FeatureScope.MACRO,
        )


def test_exogenous_dataset_parquet_roundtrip_or_clear_import_error(
    tmp_path: Path,
) -> None:
    ds = ExogenousDataset(
        data=_sample_macro_df(),
        value_cols=("sofr_rate",),
        scope=FeatureScope.MACRO,
        source="nyfed_markets",
    )
    pq_path = tmp_path / "macro.parquet"
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="pyarrow"):
            ds.to_parquet(pq_path)
        return

    ds.to_parquet(pq_path)
    loaded = ExogenousDataset.from_parquet(pq_path)
    assert loaded.source == ds.source
    assert loaded.value_cols == ds.value_cols
    pd.testing.assert_frame_equal(loaded.data, ds.data)
