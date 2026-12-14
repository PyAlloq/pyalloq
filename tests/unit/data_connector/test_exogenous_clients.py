"""Offline transport-mocked tests for Phase 1a zero-key exogenous clients."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest
from pyalloq_core.features import FeatureScope
from pyalloq_data_connector import (
    CFTCCOTClient,
    EDGARSharesOutstandingClient,
    NYFedPlumbingClient,
    OFRFundingClient,
    SectorETFProxyMapper,
    cftc_release_et_utc,
    next_us_business_day_et_utc,
)
from pyalloq_features.transformers.positioning import COTPositioningTransformer


class _FakeResponse:
    def __init__(self, payload: Any) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> Any:
        return self._payload


class _FakeSession:
    def __init__(self, routes: dict[str, Any]) -> None:
        self._routes = routes
        self.calls: list[tuple[str, dict[str, Any] | None]] = []

    def get(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 30.0,
    ) -> _FakeResponse:
        self.calls.append((url, params))
        for key, val in self._routes.items():
            if key in url:
                payload = val(url, params) if callable(val) else val
                return _FakeResponse(payload)
        raise AssertionError(f"Unexpected URL in mock session: {url}")


def test_us_calendar_release_helpers_handle_weekends_and_good_friday() -> None:
    # Friday 2024-03-22 -> next US business day Monday 2024-03-25 08:00 EDT (12:00 UTC)
    nyfed_rel = next_us_business_day_et_utc("2024-03-22", hour=8, minute=0)
    assert nyfed_rel == pd.Timestamp("2024-03-25T12:00:00Z")

    # Good Friday 2024-03-29: Tuesday 2024-03-26 COT report shifts to Monday 2024-04-01 15:30 EDT (19:30 UTC)
    cot_rel = cftc_release_et_utc("2024-03-26")
    assert cot_rel == pd.Timestamp("2024-04-01T19:30:00Z")


def test_nyfed_plumbing_client() -> None:
    payload = {
        "refRates": [
            {"effectiveDate": "2024-03-28", "type": "SOFR", "percentRate": 5.34},
            {"effectiveDate": "2024-03-28", "type": "BGCR", "percentRate": 5.32},
            {"effectiveDate": "2024-03-28", "type": "EFFR", "percentRate": 5.33},
        ]
    }
    session = _FakeSession({"markets.newyorkfed.org": payload})
    client = NYFedPlumbingClient(session=session, rate_limit_seconds=0.0)
    ds = client.fetch("2024-03-25", "2024-03-29")

    assert ds.scope == FeatureScope.MACRO
    assert len(ds.data) == 1
    assert ds.data["sofr_rate"].iloc[0] == pytest.approx(0.0534)
    assert ds.data["sofr_bgcr_spread"].iloc[0] == pytest.approx(0.0002)
    assert ds.data["sofr_effr_spread"].iloc[0] == pytest.approx(0.0001)
    # 2024-03-28 Thursday -> Good Friday 2024-03-29 skipped -> Monday 2024-04-01 08:00 EDT (12:00 UTC)
    assert ds.data["release_timestamp"].iloc[0] == pd.Timestamp("2024-04-01T12:00:00Z")


def test_ofr_funding_client() -> None:
    def _ofr_route(_url: str, params: dict[str, Any] | None) -> Any:
        mnem = (params or {}).get("mnemonic")
        if mnem == "REPO-TRI_AR_OO-P":
            return [["2024-03-27", 5.31]]
        if mnem == "REPO-DVP_AR_OO-P":
            return {
                "timeseries": {"aggregation": [{"date": "2024-03-27", "value": 5.36}]}
            }
        return [["2024-03-27", 5.33]]

    session = _FakeSession({"data.financialresearch.gov": _ofr_route})
    client = OFRFundingClient(session=session, rate_limit_seconds=0.0)
    ds = client.fetch("2024-03-25", "2024-03-29")

    assert ds.scope == FeatureScope.MACRO
    assert ds.data["ofr_triparty_repo"].iloc[0] == pytest.approx(0.0531)
    assert ds.data["ofr_dvp_repo"].iloc[0] == pytest.approx(0.0536)
    assert ds.data["repo_spread"].iloc[0] == pytest.approx(0.0005)
    assert ds.data["release_timestamp"].iloc[0] == pd.Timestamp("2024-03-28T20:00:00Z")


def test_cftc_cot_client_and_transformer_handoff() -> None:
    disagg_payload = [
        {
            "report_date_as_yyyy_mm_dd": "2024-03-19T00:00:00.000",
            "cftc_contract_market_code": "067651",
            "market_and_exchange_names": "CRUDE OIL, LIGHT SWEET",
            "m_money_positions_long_all": "250000",
            "m_money_positions_short_all": "50000",
            "prod_merc_positions_long": "300000",
            "prod_merc_positions_short": "500000",
            "open_interest_all": "1800000",
        },
        {
            "report_date_as_yyyy_mm_dd": "2024-03-26T00:00:00.000",
            "cftc_contract_market_code": "067651",
            "market_and_exchange_names": "CRUDE OIL, LIGHT SWEET",
            "m_money_positions_long_all": "270000",
            "m_money_positions_short_all": "45000",
            "prod_merc_positions_long": "295000",
            "prod_merc_positions_short": "520000",
            "open_interest_all": "1850000",
        },
    ]
    session = _FakeSession({"publicreporting.cftc.gov": disagg_payload})
    client = CFTCCOTClient(
        report_type="disaggregated",
        contract_codes=["067651"],
        session=session,
        rate_limit_seconds=0.0,
    )
    mapper = SectorETFProxyMapper(overrides={"067651": "USO"})
    ds = client.fetch("2024-03-01", "2024-03-31", entity_mapper=mapper)

    assert ds.scope == FeatureScope.ASSET
    assert ds.ticker_col == "ticker"
    assert list(ds.data["ticker"]) == ["USO", "USO"]
    # Second report 2024-03-26 shifts over Good Friday to 2024-04-01 15:30 EDT (19:30 UTC)
    assert ds.data["release_timestamp"].iloc[1] == pd.Timestamp("2024-04-01T19:30:00Z")

    # Directly consumable by existing COTPositioningTransformer
    transformer = COTPositioningTransformer(ds.data, ticker_col="ticker")
    assert "cot_net_spec_pct" in transformer.produces


def test_edgar_shares_outstanding_client() -> None:
    company_tickers = {
        "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
    }
    company_facts = {
        "facts": {
            "dei": {
                "EntityCommonStockSharesOutstanding": {
                    "units": {
                        "shares": [
                            {
                                "end": "2023-12-30",
                                "filed": "2024-02-02",
                                "val": 15_441_880_000,
                            },
                            {
                                "end": "2024-03-30",
                                "filed": "2024-05-03",
                                "val": 15_334_082_000,
                            },
                        ]
                    }
                }
            }
        }
    }
    session = _FakeSession(
        {
            "company_tickers.json": company_tickers,
            "CIK0000320193.json": company_facts,
        }
    )
    client = EDGARSharesOutstandingClient(session=session, rate_limit_seconds=0.0)
    ds = client.fetch("2023-01-01", "2024-06-01", tickers=["AAPL"])

    assert ds.scope == FeatureScope.ASSET
    assert ds.value_cols == ("shares_outstanding",)
    assert len(ds.data) == 2
    assert ds.data["shares_outstanding"].iloc[1] == pytest.approx(15_334_082_000.0)
    # Filed 2024-05-03 EDT -> 17:30 EDT = 21:30 UTC
    assert ds.data["release_timestamp"].iloc[1] == pd.Timestamp("2024-05-03T21:30:00Z")
