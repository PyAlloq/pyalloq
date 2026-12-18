"""Vendor-agnostic market data and point-in-time document adapters for PyAlloq."""

from pyalloq_data_connector.alpha_vantage import AlphaVantageClient
from pyalloq_data_connector.base import BaseDataClient
from pyalloq_data_connector.credit_plumbing import (
    ALFREDCreditClient,
    InstitutionalCreditAdapter,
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
from pyalloq_data_connector.ken_french import KenFrenchClient
from pyalloq_data_connector.mappers import (
    BaseEntityMapper,
    EDGARCIKMapper,
    OpenFIGIMapper,
    SectorETFProxyMapper,
    TabularSecurityMasterMapper,
)
from pyalloq_data_connector.microstructure import (
    BaseMicrostructureClient,
    DatabentoMicrostructureClient,
    FINRAATSClient,
    FINRARegSHOClient,
)
from pyalloq_data_connector.onchain import (
    CCXTDerivativesClient,
    DeFiLlamaClient,
)
from pyalloq_data_connector.positioning import CFTCCOTClient, OptionChainClient
from pyalloq_data_connector.yahoo_finance import YahooFinanceClient

__all__ = [
    "ALFREDCreditClient",
    "AlphaVantageClient",
    "AlphaVantageNewsClient",
    "BaseDataClient",
    "BaseDocumentClient",
    "BaseEntityMapper",
    "BaseExogenousClient",
    "BaseMicrostructureClient",
    "CCXTDerivativesClient",
    "CFTCCOTClient",
    "CompositeDocumentClient",
    "DatabentoMicrostructureClient",
    "DeFiLlamaClient",
    "DocumentCorpusStore",
    "EDGARBackend",
    "EDGARCIKMapper",
    "EDGARSharesOutstandingClient",
    "EODClient",
    "FINRAATSClient",
    "FINRARegSHOClient",
    "FinnhubClient",
    "FinnhubNewsClient",
    "InstitutionalCreditAdapter",
    "KenFrenchClient",
    "LocalDocumentClient",
    "NYFedPlumbingClient",
    "OFRFundingClient",
    "OpenFIGIMapper",
    "OptionChainClient",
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
