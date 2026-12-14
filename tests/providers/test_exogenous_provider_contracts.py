"""Transport-mocked contract tests for Phase 1b exogenous mappers and connectors."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import requests
from pyalloq_core import FeatureScope, MarketData
from pyalloq_data_connector import (
    ALFREDCreditClient,
    BaseMicrostructureClient,
    CCXTDerivativesClient,
    DatabentoMicrostructureClient,
    DeFiLlamaClient,
    EDGARCIKMapper,
    FINRAATSClient,
    FINRARegSHOClient,
    InstitutionalCreditAdapter,
    OpenFIGIMapper,
    OptionChainClient,
)
from pyalloq_features import DealerGEXAndOITransformer, PointInTimeAligner

pytestmark = pytest.mark.providers


class _MockResponse:
    def __init__(
        self,
        *,
        json_data: Any = None,
        text: str = "",
        status_code: int = 200,
    ) -> None:
        self._json = json_data
        self.text = text
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            err = requests.HTTPError(f"HTTP {self.status_code}")
            err.response = self  # type: ignore[assignment]
            raise err

    def json(self) -> Any:
        return self._json


class _MockSession:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.requests_seen: list[tuple[str, str]] = []

    def get(self, url: str, **kwargs: Any) -> _MockResponse:
        self.requests_seen.append(("GET", url))
        return self._handler("GET", url, kwargs)

    def post(self, url: str, **kwargs: Any) -> _MockResponse:
        self.requests_seen.append(("POST", url))
        return self._handler("POST", url, kwargs)


def test_openfigi_and_edgar_cik_mappers() -> None:
    def _handler(_method: str, url: str, kwargs: dict[str, Any]) -> _MockResponse:
        if "openfigi.com" in url:
            body = kwargs["json"]
            out = []
            for item in body:
                if item["idValue"] == "037833100":
                    out.append({"data": [{"ticker": "AAPL"}]})
                else:
                    out.append({"error": "No identifier found"})
            return _MockResponse(json_data=out)
        if "company_tickers.json" in url:
            return _MockResponse(json_data={"0": {"cik_str": 789019, "ticker": "MSFT"}})
        raise AssertionError(url)

    sess = _MockSession(_handler)
    figi_mapper = OpenFIGIMapper(id_type="ID_CUSIP", session=sess)
    raw = pd.DataFrame({"cusip": ["037833100", "999999999"], "val": [1.0, 2.0]})
    res = figi_mapper.resolve(raw, id_col="cusip")
    assert list(res["ticker"]) == ["AAPL"]
    # Second call hits cache with zero extra POSTs
    calls_before = len(sess.requests_seen)
    _ = figi_mapper.resolve(raw, id_col="cusip")
    assert len(sess.requests_seen) == calls_before

    cik_mapper = EDGARCIKMapper(session=sess)
    raw_cik = pd.DataFrame({"cik": ["789019", "0000000000"], "val": [5.0, 6.0]})
    res_cik = cik_mapper.resolve(raw_cik, id_col="cik")
    assert list(res_cik["ticker"]) == ["MSFT"]


def test_alfred_credit_client_vintages_and_pit_revisions() -> None:
    def _handler(_method: str, _url: str, kwargs: dict[str, Any]) -> _MockResponse:
        sid = kwargs["params"]["series_id"]
        if sid == "BAMLH0A0HYM2":
            return _MockResponse(
                json_data={
                    "observations": [
                        {
                            "date": "2024-01-02",
                            "realtime_start": "2024-01-03",
                            "value": "3.50",
                        },
                        {
                            "date": "2024-01-02",
                            "realtime_start": "2024-01-05",
                            "value": "3.65",
                        },
                    ]
                }
            )
        return _MockResponse(
            json_data={
                "observations": [
                    {
                        "date": "2024-01-02",
                        "realtime_start": "2024-01-03",
                        "value": "1.10",
                    }
                ]
            }
        )

    client = ALFREDCreditClient(
        api_key="test-key",  # pragma: allowlist secret
        series_map={"BAMLH0A0HYM2": "hy_oas", "BAMLC0A0CM": "ig_oas"},
        session=_MockSession(_handler),
        rate_limit_seconds=0.0,
    )
    ds = client.fetch("2024-01-01", "2024-01-10")
    assert ds.scope == FeatureScope.MACRO
    assert len(ds.data) == 2

    dates = pd.bdate_range("2024-01-02", "2024-01-08")
    mkt = MarketData(
        prices=pd.DataFrame({"SPY": np.full(len(dates), 470.0)}, index=dates)
    )
    aligned = PointInTimeAligner.from_exogenous(
        ds, out_name="credit", emit_revision_delta=True
    ).transform(mkt)
    # Revised value + revision delta visible after 2024-01-05 16:00 ET (on 2024-01-08)
    rev_df = aligned.features["credit_revision_delta"]
    assert rev_df.loc[
        pd.Timestamp("2024-01-08"), "hy_oas_revision_delta"
    ] == pytest.approx(0.0015)


def test_institutional_credit_adapter_with_openfigi_mapper() -> None:
    def _handler(_method: str, _url: str, _kwargs: dict[str, Any]) -> _MockResponse:
        return _MockResponse(json_data=[{"data": [{"ticker": "AAPL"}]}])

    raw_df = pd.DataFrame(
        {
            "observation_date": ["2024-01-02"],
            "cusip": ["037833100"],
            "credit_spread": [0.0085],
        }
    )
    adapter = InstitutionalCreditAdapter(
        raw_df=raw_df,
        value_cols=("credit_spread",),
        id_col="cusip",
    )
    mapper = OpenFIGIMapper(id_type="ID_CUSIP", session=_MockSession(_handler))
    ds = adapter.fetch("2024-01-01", "2024-01-05", entity_mapper=mapper)
    assert ds.scope == FeatureScope.ASSET
    assert list(ds.data["ticker"]) == ["AAPL"]
    assert ds.data["credit_spread"].iloc[0] == pytest.approx(0.0085)


def test_microstructure_reductions_and_finra_clients() -> None:
    quotes = pd.DataFrame(
        {
            "ts_event": ["2024-01-02T14:30:00Z", "2024-01-02T14:31:00Z"],
            "ticker": ["AAPL", "AAPL"],
            "bid_px": [180.0, 180.1],
            "bid_sz": [100.0, 200.0],
            "ask_px": [180.2, 180.2],
            "ask_sz": [100.0, 100.0],
        }
    )
    ofi = BaseMicrostructureClient.aggregate_ofi(quotes)
    imb = BaseMicrostructureClient.aggregate_book_imbalance(quotes)
    assert ofi["order_flow_imbalance"].iloc[0] > 0.0
    assert imb["book_imbalance"].iloc[0] > 0.0

    trades = pd.DataFrame(
        {
            "ts_event": ["2024-01-02T14:30:00Z", "2024-01-02T14:31:00Z"],
            "ticker": ["AAPL", "AAPL"],
            "price": [180.0, 180.2],
            "size": [500.0, 500.0],
            "side": ["B", "S"],
            "venue": ["D", "Q"],
        }
    )
    vpin = BaseMicrostructureClient.aggregate_vpin(trades, n_buckets=2, side_col="side")
    trf = BaseMicrostructureClient.aggregate_trf_dark_pool_ratio(trades)
    assert vpin["vpin"].iloc[0] == pytest.approx(1.0)
    assert trf["dark_pool_ratio"].iloc[0] == pytest.approx(0.5)

    # FINRA Reg SHO & FINRA ATS
    def _finra_handler(
        _method: str, url: str, _kwargs: dict[str, Any]
    ) -> _MockResponse:
        if "CNMSshvol20240102" in url:
            return _MockResponse(
                text="Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n"
                "20240102|AAPL|400|0|1000|Q\n"
            )
        if "CNMSshvol" in url:
            return _MockResponse(status_code=404)
        if "oauth2/access_token" in url:
            return _MockResponse(json_data={"access_token": "tok-123"})
        if "weeklySummary" in url:
            return _MockResponse(
                json_data=[
                    {
                        "weekStartDate": "2024-01-01",
                        "issueSymbolIdentifier": "AAPL",
                        "summaryTypeCode": "ATS_W_SMBL",
                        "totalWeeklyShareQuantity": 300000,
                    },
                    {
                        "weekStartDate": "2024-01-01",
                        "issueSymbolIdentifier": "AAPL",
                        "summaryTypeCode": "OTC_W_SMBL",
                        "totalWeeklyShareQuantity": 700000,
                    },
                ]
            )
        raise AssertionError(url)

    sess = _MockSession(_finra_handler)
    regsho = FINRARegSHOClient(session=sess, rate_limit_seconds=0.0).fetch(
        "2024-01-02", "2024-01-03", tickers=["AAPL"]
    )
    assert regsho.data["short_volume_ratio"].iloc[0] == pytest.approx(0.4)

    ats_t1 = FINRAATSClient(
        tier="T1",
        client_id="id",
        client_secret="sec",  # pragma: allowlist secret
        session=sess,
        rate_limit_seconds=0.0,
    ).fetch("2024-01-01", "2024-01-10", tickers=["AAPL"])
    assert ats_t1.data["dark_pool_ratio"].iloc[0] == pytest.approx(0.3)
    # Statutory 14-day T1 lag from week_end 2024-01-05 -> 2024-01-19
    assert ats_t1.data["release_timestamp"].iloc[0].date().isoformat() == "2024-01-19"

    ats_t2 = FINRAATSClient(
        tier="T2",
        access_token="tok",  # pragma: allowlist secret
        session=sess,
        rate_limit_seconds=0.0,
    ).fetch("2024-01-01", "2024-01-10", tickers=["AAPL"])
    # Statutory 28-day T2 lag from week_end 2024-01-05 -> 2024-02-02
    assert ats_t2.data["release_timestamp"].iloc[0].date().isoformat() == "2024-02-02"


def test_databento_client_caching_and_import_guard(tmp_path: Path) -> None:
    sample_ticks = pd.DataFrame(
        {
            "ts_event": ["2024-01-02T15:00:00Z", "2024-01-02T15:01:00Z"],
            "symbol": ["AAPL", "AAPL"],
            "price": [180.0, 180.5],
            "size": [100.0, 200.0],
            "bid_px_00": [179.9, 180.4],
            "ask_px_00": [180.1, 180.6],
            "bid_sz_00": [300.0, 400.0],
            "ask_sz_00": [200.0, 100.0],
            "venue": ["D", "X"],
        }
    )

    class _FakeStore:
        def to_df(self) -> pd.DataFrame:
            return sample_ticks

    class _FakeTimeseries:
        def __init__(self) -> None:
            self.calls = 0

        def get_range(self, **_kwargs: Any) -> _FakeStore:
            self.calls += 1
            return _FakeStore()

    class _FakeHistorical:
        def __init__(self) -> None:
            self.timeseries = _FakeTimeseries()

    fake_hist = _FakeHistorical()
    client = DatabentoMicrostructureClient(
        cache_dir=tmp_path,
        historical_client=fake_hist,
    )
    ds1 = client.fetch("2024-01-02", "2024-01-02", tickers=["AAPL"])
    ds2 = client.fetch("2024-01-02", "2024-01-02", tickers=["AAPL"])
    assert fake_hist.timeseries.calls == 1
    pd.testing.assert_frame_equal(ds1.data, ds2.data)
    assert "vpin" in ds1.value_cols
    assert "order_flow_imbalance" in ds1.value_cols
    assert "dark_pool_ratio" in ds1.value_cols

    try:
        import databento  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="databento"):
            DatabentoMicrostructureClient().fetch(
                "2024-01-02", "2024-01-02", tickers=["AAPL"]
            )


def test_option_chain_client_feeds_dealer_gex_transformer() -> None:
    chain_df = pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-02"],
            "ticker": ["AAPL", "AAPL"],
            "expiration": ["2024-02-16", "2024-02-16"],
            "strike": [180.0, 180.0],
            "option_type": ["call", "put"],
            "open_interest": [5000.0, 2500.0],
            "iv": [0.25, 0.27],
            "volume": [1000.0, 600.0],
            "quote_timestamp": ["2024-01-02T20:00:00Z", "2024-01-02T20:00:00Z"],
        }
    )
    client = OptionChainClient(mode="local", option_chain_df=chain_df)
    raw_chain = client.fetch_option_chain(tickers=["AAPL"])
    ds = client.fetch("2024-01-01", "2024-01-05", tickers=["AAPL"])
    assert ds.data["put_call_oi_ratio"].iloc[0] == pytest.approx(0.5)

    dates = pd.bdate_range("2024-01-02", "2024-01-05")
    mkt = MarketData(
        prices=pd.DataFrame({"AAPL": np.full(len(dates), 180.0)}, index=dates)
    )
    gex_out = DealerGEXAndOITransformer(raw_chain).transform(mkt)
    assert np.isfinite(
        gex_out.features["dealer_gex"].loc[pd.Timestamp("2024-01-02"), "AAPL"]
    )


def test_defillama_and_ccxt_clients() -> None:
    def _llama_handler(
        _method: str, url: str, _kwargs: dict[str, Any]
    ) -> _MockResponse:
        if "stablecoincharts" in url:
            base_epoch = int(pd.Timestamp("2024-01-01T00:00:00Z").timestamp())
            return _MockResponse(
                json_data=[
                    {
                        "date": base_epoch + i * 86400,
                        "totalCirculatingUSD": {"peggedUSD": 1.3e11 + i * 1e8},
                    }
                    for i in range(10)
                ]
            )
        return _MockResponse(
            json_data={
                "tvl": [
                    {
                        "date": int(pd.Timestamp("2024-01-01T00:00:00Z").timestamp())
                        + i * 86400,
                        "totalLiquidityUSD": 5e9,
                    }
                    for i in range(10)
                ]
            }
        )

    llama = DeFiLlamaClient(
        session=_MockSession(_llama_handler), rate_limit_seconds=0.0
    )
    ds_stable = llama.fetch("2024-01-01", "2024-01-10")
    assert ds_stable.scope == FeatureScope.MACRO
    assert len(ds_stable.data) == 10
    assert ds_stable.data["stablecoin_supply_7d_pct"].iloc[-1] > 0.0

    class _FakeExchange:
        def fetch_funding_rate_history(
            self, _sym: str, *, since: int = 0, limit: int = 1000
        ) -> list[dict[str, Any]]:
            t1 = int(pd.Timestamp("2024-01-02T08:00:00Z").timestamp() * 1000)
            t2 = int(pd.Timestamp("2024-01-02T16:00:00Z").timestamp() * 1000)
            return [
                {"timestamp": t1, "fundingRate": 0.0001},
                {"timestamp": t2, "fundingRate": 0.0002},
            ]

        def fetch_open_interest(self, _sym: str) -> dict[str, Any]:
            return {"openInterestAmount": 42_000.0}

        def fetch_order_book(self, _sym: str, *, limit: int = 20) -> dict[str, Any]:
            return {"bids": [[50000.0, 3.0]], "asks": [[50001.0, 1.0]]}

    ccxt_client = CCXTDerivativesClient(
        exchange=_FakeExchange(), rate_limit_seconds=0.0
    )
    ds_fund = ccxt_client.fetch("2024-01-01", "2024-01-03", tickers=["BTC/USDT:USDT"])
    assert ds_fund.data["perp_funding_rate"].iloc[0] == pytest.approx(0.0003)

    snap = ccxt_client.fetch_live_snapshot(["BTC/USDT:USDT"])
    assert snap.metadata["live_only"] is True
    assert snap.data["open_interest"].iloc[0] == pytest.approx(42_000.0)
    assert snap.data["book_imbalance"].iloc[0] == pytest.approx(0.5)

    try:
        import ccxt  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="ccxt"):
            CCXTDerivativesClient().fetch(
                "2024-01-01", "2024-01-03", tickers=["BTC/USDT:USDT"]
            )
