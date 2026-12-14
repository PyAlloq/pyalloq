"""Opt-in live network smoke tests for Phase 1a zero-key exogenous connectors."""

from __future__ import annotations

import datetime as dt

import pytest
from pyalloq_data_connector import (
    CFTCCOTClient,
    DeFiLlamaClient,
    EDGARSharesOutstandingClient,
    FINRARegSHOClient,
    NYFedPlumbingClient,
    OFRFundingClient,
)

pytestmark = pytest.mark.network


def test_live_nyfed_plumbing_smoke() -> None:
    end = dt.datetime.now(tz=dt.UTC).date()
    start = end - dt.timedelta(days=14)
    ds = NYFedPlumbingClient().fetch(start.isoformat(), end.isoformat())
    assert not ds.data.empty


def test_live_ofr_funding_smoke() -> None:
    end = dt.datetime.now(tz=dt.UTC).date()
    start = end - dt.timedelta(days=30)
    ds = OFRFundingClient().fetch(start.isoformat(), end.isoformat())
    assert not ds.data.empty


def test_live_cftc_cot_smoke() -> None:
    ds = CFTCCOTClient(contract_codes=["067651"]).fetch("2024-01-01", "2024-03-31")
    assert not ds.data.empty


def test_live_edgar_shares_smoke() -> None:
    ds = EDGARSharesOutstandingClient().fetch(
        "2023-01-01", "2025-01-01", tickers=["AAPL"]
    )
    assert not ds.data.empty


def test_live_defillama_smoke() -> None:
    end = dt.datetime.now(tz=dt.UTC).date()
    start = end - dt.timedelta(days=14)
    ds = DeFiLlamaClient().fetch(start.isoformat(), end.isoformat())
    assert not ds.data.empty


def test_live_finra_regsho_smoke() -> None:
    end = dt.datetime.now(tz=dt.UTC).date()
    start = end - dt.timedelta(days=10)
    ds = FINRARegSHOClient().fetch(start.isoformat(), end.isoformat(), tickers=["AAPL"])
    assert not ds.data.empty
