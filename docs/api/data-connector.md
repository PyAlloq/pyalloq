# Data Connector API Reference

---

## Base

::: pyalloq_data_connector.base.BaseDataClient

---

## Yahoo Finance

::: pyalloq_data_connector.yahoo_finance.YahooFinanceClient

---

## Alpha Vantage

::: pyalloq_data_connector.alpha_vantage.AlphaVantageClient

---

## Finnhub

::: pyalloq_data_connector.finnhub.FinnhubClient

---

## EOD Historical Data

::: pyalloq_data_connector.eod.EODClient

---

## Point-in-Time Document Clients

::: pyalloq_data_connector.documents.BaseDocumentClient

::: pyalloq_data_connector.documents.LocalDocumentClient

::: pyalloq_data_connector.documents.DocumentCorpusStore

::: pyalloq_data_connector.documents.SECEdgarDocumentClient

::: pyalloq_data_connector.documents.FinnhubNewsClient

::: pyalloq_data_connector.documents.AlphaVantageNewsClient

::: pyalloq_data_connector.documents.RSSDocumentClient

::: pyalloq_data_connector.documents.CompositeDocumentClient

---

## Bitemporal Exogenous Connectors & Entity Mappers

::: pyalloq_data_connector.exogenous_base.BaseExogenousClient

::: pyalloq_data_connector.mappers.BaseEntityMapper

::: pyalloq_data_connector.mappers.TabularSecurityMasterMapper

::: pyalloq_data_connector.mappers.SectorETFProxyMapper

::: pyalloq_data_connector.mappers.OpenFIGIMapper

::: pyalloq_data_connector.mappers.EDGARCIKMapper

::: pyalloq_data_connector.credit_plumbing.NYFedPlumbingClient

::: pyalloq_data_connector.credit_plumbing.OFRFundingClient

::: pyalloq_data_connector.credit_plumbing.ALFREDCreditClient

::: pyalloq_data_connector.credit_plumbing.InstitutionalCreditAdapter

::: pyalloq_data_connector.microstructure.BaseMicrostructureClient

::: pyalloq_data_connector.microstructure.FINRARegSHOClient

::: pyalloq_data_connector.microstructure.FINRAATSClient

::: pyalloq_data_connector.microstructure.DatabentoMicrostructureClient

::: pyalloq_data_connector.positioning.CFTCCOTClient

::: pyalloq_data_connector.positioning.OptionChainClient

::: pyalloq_data_connector.fundamentals.EDGARSharesOutstandingClient

::: pyalloq_data_connector.onchain.DeFiLlamaClient

::: pyalloq_data_connector.onchain.CCXTDerivativesClient
