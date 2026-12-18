# Data Connectors

Data connectors fetch raw market data from external vendors and normalize it into a standardized `MarketData` object. All connectors inherit from `BaseDataConnector`.

---

## Yahoo Finance (`YahooFinanceClient`)

Free, no API key required. Suitable for research and prototyping.

```python
from pyalloq_data_connector.yahoo_finance import YahooFinanceClient

client = YahooFinanceClient()
data = client.get_market_data(
    tickers=["AAPL", "MSFT", "GOOGL", "AMZN"],
    start="2020-01-01",
    end="2024-01-01",
)
```

---

## Kenneth French Data Library (`KenFrenchClient`)

Fetch survivorship-bias-free **10, 30, or 49 Industry Portfolios** and **Fama-French 3- or 5-Factor** datasets on demand directly from Dartmouth Tuck (zero bundled data in the wheel; archives are cached locally under `~/.cache/pyalloq/ken_french/`):

```python
import pyalloq as pq

# 10 (fast demo), 30, or 49 (DeMiguel et al. benchmark) Industry Portfolios
# Automatically attaches annualized RF -> data.risk_free_rate and FF5 -> data.features["ff5_factors"]
data = pq.load_fama_french_industries(
    n_industries=49,
    freq="daily",       # "daily" or "monthly" (Note: WalkForwardEngine currently uses daily 252 annualization)
    weighting="value",  # "value" or "equal"
    start="2005-01-01",
    factors="ff5",      # "ff5", "ff3", or None
)

# Compare allocators and inspect Newey-West HAC factor exposures ("alpha vs. factor beta?")
report = pq.compare(data, strategies=["equal_weight", "risk_parity", "hrp", "min_vol"])
print(report.factor_exposures("hrp"))
```

You can also use `KenFrenchClient` directly for raw decimal factor or industry return DataFrames:

```python
from pyalloq import KenFrenchClient

kf = KenFrenchClient()
ff5_df = kf.get_factors("ff5", freq="monthly", start="1990-01-01")
ind49_df = kf.get_industry_returns(49, freq="monthly", weighting="value")
```

---

## Alpha Vantage (`AlphaVantageClient`)

Requires a free or premium API key from [alphavantage.co](https://www.alphavantage.co/).

```python
from pyalloq_data_connector.alpha_vantage import AlphaVantageClient

client = AlphaVantageClient(api_key="YOUR_API_KEY")
data = client.get_market_data(
    tickers=["AAPL", "MSFT"],
    start="2022-01-01",
    end="2024-01-01",
)
```

---

## Finnhub (`FinnhubClient`)

Real-time and historical stock data. Requires an API key from [finnhub.io](https://finnhub.io/).

```python
from pyalloq_data_connector.finnhub import FinnhubClient

client = FinnhubClient(api_key="YOUR_API_KEY")
data = client.get_market_data(
    tickers=["AAPL", "MSFT"],
    start="2023-01-01",
    end="2024-01-01",
)
```

---

## EOD Historical Data (`EODClient`)

Comprehensive global market data. Requires an API key from [eodhd.com](https://eodhd.com/).

```python
from pyalloq_data_connector.eod import EODClient

client = EODClient(api_key="YOUR_API_KEY")
data = client.get_market_data(
    tickers=["AAPL.US", "MSFT.US"],
    start="2020-01-01",
    end="2024-01-01",
)
```

---

## Kenneth French Data Library (`KenFrenchClient`)

Fetch survivorship-bias-free **10, 30, or 49 Industry Portfolios** and **Fama-French 3- or 5-Factor** datasets on demand directly from Dartmouth Tuck (zero bundled data in the wheel; archives are cached locally under `~/.cache/pyalloq/ken_french/`):

```python
import pyalloq as pq

# 10 (fast demo), 30, or 49 (DeMiguel et al. benchmark) Industry Portfolios
# Automatically attaches annualized RF -> data.risk_free_rate and FF5 -> data.features["ff5_factors"]
data = pq.load_fama_french_industries(
    n_industries=49,
    freq="daily",       # "daily" or "monthly" (Note: WalkForwardEngine currently uses daily 252 annualization)
    weighting="value",  # "value" or "equal"
    start="2005-01-01",
    factors="ff5",      # "ff5", "ff3", or None
)

# Compare allocators and inspect Newey-West HAC factor exposures ("alpha vs. factor beta?")
report = pq.compare(data, strategies=["equal_weight", "risk_parity", "hrp", "min_vol"])
print(report.factor_exposures("hrp"))
```

You can also use `KenFrenchClient` directly for raw decimal factor or industry return DataFrames:

```python
from pyalloq import KenFrenchClient

kf = KenFrenchClient()
ff5_df = kf.get_factors("ff5", freq="monthly", start="1990-01-01")
ind49_df = kf.get_industry_returns(49, freq="monthly", weighting="value")
```

---

## Adding Features to MarketData

After fetching prices, attach time-series features to your `MarketData`:

```python
from pyalloq_core.data import MarketData

# Fetch volume separately if your connector doesn't include it
volume_df = ...  # pd.DataFrame with same index as data.prices

enriched_data = MarketData(
    prices=data.prices,
    features={
        "volume": volume_df,
    },
    risk_free_rate=0.04,
)
```

---

## Implementing a Custom Connector

```python
from pyalloq_data_connector.base import BaseDataConnector
from pyalloq_core.data import MarketData
import pandas as pd

class MyDataConnector(BaseDataConnector):
    def get_market_data(
        self, tickers: list[str], start: str, end: str
    ) -> MarketData:
        # fetch from your data source
        prices = pd.DataFrame(...)
        return MarketData(prices=prices)
```

---

## Exogenous & Alternative Data Connectors

Zero-key bitemporal feeds return an `ExogenousDataset` stamped with both
`observation_date` and UTC `release_timestamp`, then align strictly into
`MarketData` via `ExogenousFeatureBridge`:

```python
from pyalloq_data_connector import (
    CFTCCOTClient,
    EDGARSharesOutstandingClient,
    NYFedPlumbingClient,
    OFRFundingClient,
)
from pyalloq_features import ExogenousFeatureBridge

nyfed_ds = NYFedPlumbingClient().fetch("2023-01-01", "2024-01-01")
ofr_ds = OFRFundingClient().fetch("2023-01-01", "2024-01-01")
shares_ds = EDGARSharesOutstandingClient().fetch(
    "2023-01-01", "2024-01-01", tickers=data.assets
)

bridge = ExogenousFeatureBridge(
    [nyfed_ds, ofr_ds, shares_ds],
    compute_market_cap=True,
)
enriched = bridge.transform(data)
```

### Authenticated, Paid-Tier & Crypto/Options Feeds

Install optional vendor extras only when needed:

```bash
pip install "pyalloq-data-connector[microstructure]"  # Databento
pip install "pyalloq-data-connector[crypto]"          # CCXT
```

- **True Vintage Credit (`ALFREDCreditClient`)**: Requires a free FRED API key (`FRED_API_KEY`); preserves ALFRED `realtime_start` vintages rather than revised latest values.
- **FINRA Short & Dark Pools (`FINRARegSHOClient`, `FINRAATSClient`)**: Reg SHO daily short volume is zero-auth; weekly ATS dark-pool summaries require free FINRA Developer OAuth credentials (`FINRA_CLIENT_ID` / `FINRA_CLIENT_SECRET`) and enforce statutory 14-day (Tier 1) / 28-day (Tier 2) publication lags.
- **Microstructure (`DatabentoMicrostructureClient`)**: Defaults to `dataset="DBEQ.BASIC"`, `schema="tbbo"`, reduces ticks/quotes to daily OFI, book imbalance, VPIN, and (when SIP TRF codes exist) dark-pool ratio, with local CSV caching via `cache_dir`.
- **Entity Resolution (`OpenFIGIMapper`, `EDGARCIKMapper`, `TabularSecurityMasterMapper`)**: `EDGARCIKMapper` maps *current* active SEC CIKs only (carries survivorship/rename bias); use `TabularSecurityMasterMapper` for strict historical point-in-time mapping.
- **Live-Only Snapshots**: `CCXTDerivativesClient.fetch()` returns backtestable historical perpetual funding rates, whereas `CCXTDerivativesClient.fetch_live_snapshot()` (OI + L2 imbalance) and `OptionChainClient(mode="yahoo")` return live snapshots only (use `OptionChainClient(mode="local")` for historical `DealerGEXAndOITransformer` archives).

### Modality, Scope & Auth Reference Table

| Client Class | Modality | Scope / Role | Auth / Extra | Mathematical Spec |
|---|---|---|---|---|
| `NYFedPlumbingClient` | SOFR, BGCR, TGCR, EFFR, OBFR spreads | `MACRO` / `REGIME` | Free (no key) | [Credit & Repo Plumbing](../mathematics/exogenous-and-microstructure.md#3-credit-plumbing-macro-funding-cross-market-signals) |
| `OFRFundingClient` | Tri-party vs. DVP repo spread | `MACRO` / `REGIME` | Free (no key) | [Credit & Repo Plumbing](../mathematics/exogenous-and-microstructure.md#3-credit-plumbing-macro-funding-cross-market-signals) |
| `ALFREDCreditClient` | Vintage HY/IG/CCC OAS & yield curves | `MACRO` / `REGIME` | Free `FRED_API_KEY` | [Bitemporal PiT Alignment](../mathematics/exogenous-and-microstructure.md#1-bitemporal-point-in-time-pit-alignment-causal-admissibility) |
| `FINRARegSHOClient` | Daily consolidated short volume ratio | `ASSET` / `LIQUIDITY` | Free (no key) | [Short-Volume Ratios](../mathematics/exogenous-and-microstructure.md#2d-off-exchange-dark-pool-reg-sho-short-volume-ratios) |
| `FINRAATSClient` | Weekly ATS dark-pool share (14d/28d lag) | `ASSET` / `LIQUIDITY` | Free FINRA OAuth | [Dark-Pool Ratios](../mathematics/exogenous-and-microstructure.md#2d-off-exchange-dark-pool-reg-sho-short-volume-ratios) |
| `DatabentoMicrostructureClient` | Intraday-to-daily OFI, VPIN, BI, TRF share | `ASSET` / `LIQUIDITY` | Key + `[microstructure]` | [OFI & VPIN Reductions](../mathematics/exogenous-and-microstructure.md#2-intraday-to-daily-microstructure-reductions) |
| `EDGARSharesOutstandingClient` | Filing-stamped XBRL shares & PiT MCap | `ASSET` / `CONTEXT` | Free (User-Agent) | [PiT Market Cap](../mathematics/exogenous-and-microstructure.md#3-credit-plumbing-macro-funding-cross-market-signals) |
| `CFTCCOTClient` | Disaggregated managed-money positioning | `MACRO` / `POSITIONING` | Free (no key) | [Positioning](../mathematics/exogenous-and-microstructure.md#3-credit-plumbing-macro-funding-cross-market-signals) |
| `DeFiLlamaClient` | Stablecoin supply & 7d velocity / TVL | `MACRO` / `REGIME` | Free (no key) | [On-Chain Liquidity](../mathematics/exogenous-and-microstructure.md#3-credit-plumbing-macro-funding-cross-market-signals) |
| `CCXTDerivativesClient` | Perp funding history & live OI/L2 imbalance | `ASSET` / `RISK` | `[crypto]` (public API) | [Crypto Derivatives](../mathematics/exogenous-and-microstructure.md#3-credit-plumbing-macro-funding-cross-market-signals) |

### Point-in-Time Entity Resolution (`TabularSecurityMasterMapper`)

Resolve vendor entity identifiers (CUSIP, CIK, or vendor symbols) across ticker renames and delistings without survivorship bias:

```python
import pandas as pd
from pyalloq_data_connector import TabularSecurityMasterMapper

master_df = pd.DataFrame([
    {"vendor_id": "0001326801", "ticker": "FB",   "effective_start": "2012-05-18", "effective_end": "2022-06-08"},
    {"vendor_id": "0001326801", "ticker": "META", "effective_start": "2022-06-09", "effective_end": "2099-12-31"},
])
mapper = TabularSecurityMasterMapper(master_df)
resolved = mapper.resolve(raw_df, id_col="cik", as_of_col="observation_date", out_col="ticker")
```
