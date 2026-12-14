"""Unit tests for point-in-time and ETF proxy entity mappers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from pyalloq_data_connector.mappers import (
    SectorETFProxyMapper,
    TabularSecurityMasterMapper,
)


def test_tabular_security_master_point_in_time_resolution(tmp_path: Path) -> None:
    master_df = pd.DataFrame(
        {
            "vendor_id": ["001326801", "001326801", "000320193"],
            "ticker": ["FB", "META", "AAPL"],
            "effective_start": ["2012-05-18", "2022-06-09", "1980-12-12"],
            "effective_end": ["2022-06-08", None, None],
        }
    )
    csv_path = tmp_path / "sec_master.csv"
    master_df.to_csv(csv_path, index=False)

    mapper = TabularSecurityMasterMapper.from_csv(csv_path, drop_unmapped=True)
    raw = pd.DataFrame(
        {
            "cik": ["001326801", "001326801", "000320193", "999999999"],
            "observation_date": [
                "2021-12-31",
                "2023-03-31",
                "2023-03-31",
                "2023-03-31",
            ],
            "val": [1.0, 2.0, 3.0, 4.0],
        }
    )
    resolved = mapper.resolve(raw, id_col="cik")
    assert list(resolved["ticker"]) == ["FB", "META", "AAPL"]
    assert list(resolved["val"]) == [1.0, 2.0, 3.0]


def test_sector_etf_proxy_mapper_defaults_and_overrides() -> None:
    mapper = SectorETFProxyMapper(overrides={"corn": "CORN"}, drop_unmapped=False)
    raw = pd.DataFrame(
        {
            "commodity": ["Energy", "hy_credit", "CORN", "unknown_tag"],
            "signal": [0.1, 0.2, 0.3, 0.4],
        }
    )
    resolved = mapper.resolve(raw, id_col="commodity")
    assert resolved["ticker"].iloc[0] == "XLE"
    assert resolved["ticker"].iloc[1] == "HYG"
    assert resolved["ticker"].iloc[2] == "CORN"
    assert pd.isna(resolved["ticker"].iloc[3])

    with pytest.raises(ValueError, match="missing id_col"):
        mapper.resolve(raw, id_col="nonexistent")
