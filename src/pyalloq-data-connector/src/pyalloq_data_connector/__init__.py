"""Vendor-agnostic market data and point-in-time document adapters for PyAlloq."""

from pyalloq_data_connector.alpha_vantage import AlphaVantageClient
from pyalloq_data_connector.base import BaseDataClient
from pyalloq_data_connector.credit_plumbing import (
    NYFedPlumbingClient,
    OFRFundingClient,
)
from pyalloq_data_connector.documents import (
    AlphaVantageNewsClient,
    BaseDocumentClient,
    CompositeDocumentClient,
    DocumentCorpusStore,
    EDGARBackend,
    FinnhubNewsClient,
    LocalDocumentClient,
    RSSDocumentClient,
    SECEdgarDocumentClient,
    load_corpus_csv,
    load_corpus_jsonl,
    load_corpus_parquet,
    normalize_utc_datetime,
    save_corpus_csv,
    save_corpus_jsonl,
    save_corpus_parquet,
)
from pyalloq_data_connector.eod import EODClient
from pyalloq_data_connector.exogenous_base import (
    BaseExogenousClient,
    cftc_release_et_utc,
    next_us_business_day_et_utc,
)
from pyalloq_data_connector.finnhub import FinnhubClient
from pyalloq_data_connector.fundamentals import EDGARSharesOutstandingClient
from pyalloq_data_connector.mappers import (
    BaseEntityMapper,
    SectorETFProxyMapper,
    TabularSecurityMasterMapper,
)
from pyalloq_data_connector.positioning import CFTCCOTClient
from pyalloq_data_connector.yahoo_finance import YahooFinanceClient

__all__ = [
    "AlphaVantageClient",
    "AlphaVantageNewsClient",
    "BaseDataClient",
    "BaseDocumentClient",
    "BaseEntityMapper",
    "BaseExogenousClient",
    "CFTCCOTClient",
    "CompositeDocumentClient",
    "DocumentCorpusStore",
    "EDGARBackend",
    "EDGARSharesOutstandingClient",
    "EODClient",
    "FinnhubClient",
    "FinnhubNewsClient",
    "LocalDocumentClient",
    "NYFedPlumbingClient",
    "OFRFundingClient",
    "RSSDocumentClient",
    "SECEdgarDocumentClient",
    "SectorETFProxyMapper",
    "TabularSecurityMasterMapper",
    "YahooFinanceClient",
    "cftc_release_et_utc",
    "load_corpus_csv",
    "load_corpus_jsonl",
    "load_corpus_parquet",
    "next_us_business_day_et_utc",
    "normalize_utc_datetime",
    "save_corpus_csv",
    "save_corpus_jsonl",
    "save_corpus_parquet",
]
