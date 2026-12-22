"""Offline mocked unit tests for KenFrenchClient (10/30/49 Industries & FF3/FF5 Factors)."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import requests
from pyalloq_data_connector.ken_french import KEN_FRENCH_BASE_URL, KenFrenchClient


def _make_zip_bytes(csv_text: str, filename: str = "dataset.csv") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(filename, csv_text.encode("utf-8"))
    return buf.getvalue()


def _sample_industry_csv(freq: str = "daily", n_cols: int = 10) -> str:
    cols = ",".join(f"Ind{i + 1}" for i in range(n_cols))
    if freq == "daily":
        dates = ["20240102", "20240103", "20240104", "20240105", "20240108"]
        vw_rows = []
        ew_rows = []
        for idx, d in enumerate(dates):
            vals_vw = [
                "-99.99"
                if (idx == 0 and c == n_cols - 1)
                else f"{0.5 + 0.1 * c + 0.05 * idx:.2f}"
                for c in range(n_cols)
            ]
            vals_ew = [f"{0.2 + 0.1 * c:.2f}" for c in range(n_cols)]
            vw_rows.append(f"{d}," + ",".join(vals_vw))
            ew_rows.append(f"{d}," + ",".join(vals_ew))
        return "\n".join(
            [
                "This file was created by CMPT_IND_RETS.",
                "",
                "  Average Value Weighted Returns -- Daily",
                f",{cols}",
                *vw_rows,
                "",
                "  Average Equal Weighted Returns -- Daily",
                f",{cols}",
                *ew_rows,
                "",
                "  Copyright Kenneth R. French",
            ]
        )

    dates = ["202401", "202402", "202403", "202404"]
    vw_rows = []
    ew_rows = []
    for idx, d in enumerate(dates):
        vals_vw = [
            "-999"
            if (idx == 0 and c == n_cols - 1)
            else f"{1.0 + 0.2 * c + 0.1 * idx:.2f}"
            for c in range(n_cols)
        ]
        vals_ew = [f"{0.8 + 0.2 * c:.2f}" for c in range(n_cols)]
        vw_rows.append(f"{d}," + ",".join(vals_vw))
        ew_rows.append(f"{d}," + ",".join(vals_ew))
    return "\n".join(
        [
            "  Average Value Weighted Returns -- Monthly",
            f",{cols}",
            *vw_rows,
            "",
            "  Average Equal Weighted Returns -- Monthly",
            f",{cols}",
            *ew_rows,
            "",
            "  Average Value Weighted Returns -- Annual",
            f",{cols}",
            "2024," + ",".join(["10.00"] * n_cols),
        ]
    )


def _sample_factors_csv(model: str = "ff5", freq: str = "daily") -> str:
    cols = "Mkt-RF,SMB,HML,RMW,CMA,RF" if model == "ff5" else "Mkt-RF,SMB,HML,RF"
    if freq == "daily":
        dates = ["20240102", "20240103", "20240104", "20240105", "20240108"]
        n_f = 5 if model == "ff5" else 3
        rows = [
            f"{d}," + ",".join([f"{0.1 * (k + 1):.2f}" for k in range(n_f)] + ["0.02"])
            for d in dates
        ]
        return "\n".join(["Fama/French Factors", f",{cols}", *rows])

    dates = ["202401", "202402", "202403", "202404"]
    n_f = 5 if model == "ff5" else 3
    rows = [
        f"{d}," + ",".join([f"{0.5 * (k + 1):.2f}" for k in range(n_f)] + ["0.40"])
        for d in dates
    ]
    return "\n".join(
        [
            "Fama/French Monthly Factors",
            f",{cols}",
            *rows,
            "",
            "Annual Factors",
            f",{cols}",
            "2024," + ",".join(["5.00"] * (n_f + 1)),
        ]
    )


def _mock_requests_router(url: str, timeout: float = 30.0) -> MagicMock:
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    if "10_Industry_Portfolios_daily" in url:
        resp.content = _make_zip_bytes(_sample_industry_csv("daily", 10))
    elif "30_Industry_Portfolios_daily" in url:
        resp.content = _make_zip_bytes(_sample_industry_csv("daily", 30))
    elif "49_Industry_Portfolios_daily" in url:
        resp.content = _make_zip_bytes(_sample_industry_csv("daily", 49))
    elif "49_Industry_Portfolios_CSV" in url:
        resp.content = _make_zip_bytes(_sample_industry_csv("monthly", 49))
    elif "5_Factors_2x3_daily" in url:
        resp.content = _make_zip_bytes(_sample_factors_csv("ff5", "daily"))
    elif "5_Factors_2x3_CSV" in url:
        resp.content = _make_zip_bytes(_sample_factors_csv("ff5", "monthly"))
    elif "Research_Data_Factors_daily" in url:
        resp.content = _make_zip_bytes(_sample_factors_csv("ff3", "daily"))
    elif "Research_Data_Factors_CSV" in url:
        resp.content = _make_zip_bytes(_sample_factors_csv("ff3", "monthly"))
    else:
        raise AssertionError(f"Unexpected URL: {url}")
    return resp


def test_ken_french_industries_daily_monthly_and_sentinels(tmp_path: Path) -> None:
    client = KenFrenchClient(cache_dir=tmp_path)
    with patch("requests.get", side_effect=_mock_requests_router):
        df10_vw = client.get_industry_returns(10, freq="daily", weighting="value")
        df10_ew = client.get_industry_returns(10, freq="daily", weighting="equal")
        df30 = client.get_industry_returns(30, freq="daily")
        df49_m = client.get_industry_returns(49, freq="monthly", weighting="value")

    assert df10_vw.shape == (5, 10)
    assert np.isnan(df10_vw.iloc[0, -1])  # -99.99 sentinel converted to NaN
    assert np.isclose(df10_vw.iloc[0, 0], 0.005)
    assert np.isclose(df10_ew.iloc[0, 0], 0.002)
    assert df30.shape == (5, 30)
    assert df49_m.shape == (4, 49)
    assert np.isnan(df49_m.iloc[0, -1])  # -999 sentinel converted to NaN
    assert df49_m.index[-1] == pd.Timestamp("2024-04-30")


def test_ken_french_factors_and_date_slicing(tmp_path: Path) -> None:
    client = KenFrenchClient(cache_dir=tmp_path)
    with patch("requests.get", side_effect=_mock_requests_router):
        ff5 = client.get_factors(
            "ff5", freq="daily", start="2024-01-03", end="2024-01-05"
        )
        ff3_m = client.get_factors("ff3", freq="monthly")

    assert list(ff5.columns) == ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]
    assert len(ff5) == 3
    assert np.isclose(ff5.iloc[0]["Mkt-RF"], 0.001)
    assert np.isclose(ff5.iloc[0]["RF"], 0.0002)
    assert list(ff3_m.columns) == ["Mkt-RF", "SMB", "HML", "RF"]
    assert len(ff3_m) == 4  # Annual table ignored


def test_ken_french_market_data_roundtrip_and_factors(tmp_path: Path) -> None:
    client = KenFrenchClient(cache_dir=tmp_path)
    with patch("requests.get", side_effect=_mock_requests_router):
        md_daily = client.get_industry_market_data(
            49, freq="daily", factors="ff5", dropna_assets=True
        )
        md_monthly = client.get_industry_market_data(
            49, freq="monthly", factors="ff3", dropna_assets=False
        )
        md_no_fac = client.get_industry_market_data(
            10, freq="daily", factors=None, dropna_assets=True
        )

    # Ind49 had -99.99 on day 0, so dropna_assets=True drops it -> 48 assets
    assert len(md_daily.assets) == 48
    assert "ff5_factors" in md_daily.features
    assert "RF" not in md_daily.features["ff5_factors"].columns
    assert isinstance(md_daily.risk_free_rate, pd.Series)
    assert np.allclose(md_daily.risk_free_rate.to_numpy(), 0.0002 * 252.0)

    # Cumulative wealth index anchored at 100.0 reproduces EVERY decimal return incl. first period
    reconstructed = md_daily.get_returns()
    assert len(reconstructed) == 5
    assert np.isclose(reconstructed.iloc[0, 0], 0.0050, atol=1e-10)
    assert np.isclose(reconstructed.iloc[1, 0], 0.0055, atol=1e-10)
    assert np.allclose(md_daily.prices.iloc[0].to_numpy(), 100.0)

    # Monthly RF annualizes by 12 and includes base-100 anchor row
    assert len(md_monthly.assets) == 49
    assert len(md_monthly.prices) == 5  # 1 anchor + 4 months
    assert md_monthly.prices.index[0] == pd.Timestamp("2023-12-31")
    assert np.isclose(
        md_monthly.prices["Ind1"].pct_change().dropna().iloc[0], 0.01, atol=1e-10
    )
    # Ind49 had -999 on month 0 (2024-01-31) and starts on 2024-02-29 (1.0% + 0.2*48 + 0.1*1 = 10.7%)
    assert np.isnan(md_monthly.prices["Ind49"].iloc[0])
    assert np.isclose(md_monthly.prices["Ind49"].iloc[1], 100.0)
    assert np.isclose(
        md_monthly.prices["Ind49"].pct_change().dropna().iloc[0], 0.107, atol=1e-10
    )
    assert "ff3_factors" in md_monthly.features
    assert isinstance(md_monthly.risk_free_rate, pd.Series)
    assert np.allclose(md_monthly.risk_free_rate.to_numpy(), 0.004 * 12.0)

    # factors=None leaves risk_free_rate=0.0 and empty features
    assert md_no_fac.features == {}
    assert md_no_fac.risk_free_rate == 0.0
    assert len(md_no_fac.get_returns()) == 5
    assert np.isclose(md_no_fac.get_returns().iloc[0, 0], 0.0050, atol=1e-10)


def test_ken_french_disk_cache_and_force_refresh(tmp_path: Path) -> None:
    client = KenFrenchClient(cache_dir=tmp_path)
    with patch("requests.get", side_effect=_mock_requests_router) as mock_get:
        client.get_industry_returns(10, freq="daily")
        assert mock_get.call_count == 1
        assert (
            mock_get.call_args.args[0]
            == f"{KEN_FRENCH_BASE_URL}10_Industry_Portfolios_daily_CSV.zip"
        )

        # Second call hits local cache -> zero HTTP calls
        client.get_industry_returns(10, freq="daily")
        assert mock_get.call_count == 1

        # force_refresh=True bypasses cache
        client.get_industry_returns(10, freq="daily", force_refresh=True)
        assert mock_get.call_count == 2


def test_ken_french_validation_and_network_errors(tmp_path: Path) -> None:
    client = KenFrenchClient(cache_dir=tmp_path)

    with pytest.raises(ValueError, match="Unsupported n_industries"):
        client.get_industry_returns(12)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Unsupported freq"):
        client.get_industry_returns(10, freq="weekly")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Unsupported weighting"):
        client.get_industry_returns(10, weighting="cap")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Unsupported factor model"):
        client.get_factors("ff6")  # type: ignore[arg-type]

    with (
        patch("requests.get", side_effect=requests.ConnectionError("offline")),
        pytest.raises(RuntimeError, match="load_sample_etfs"),
    ):
        client.get_factors("ff5", freq="daily")
