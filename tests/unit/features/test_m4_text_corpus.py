from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytest
from pyalloq_core.clock import DecisionClock
from pyalloq_core.data import MarketData
from pyalloq_core.documents import DocumentCorpus, TextDocument
from pyalloq_features.core import UnfittedTransformerError
from pyalloq_features.transformers import (
    AttentionAndDisagreementTransformer,
    CompressedEmbeddingTransformer,
    FilingDriftTransformer,
)


def _make_md(n_days: int = 25) -> MarketData:
    idx = pd.date_range("2025-01-06", periods=n_days, freq="B")
    prices = pd.DataFrame(
        100.0 + np.arange(n_days)[:, None] * np.ones((1, 2)),
        index=idx,
        columns=["AAPL", "MSFT"],
    )
    return MarketData(prices=prices)


class _DummyEmbedder:
    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), 3), dtype=np.float64)
        for i, txt in enumerate(texts):
            low = txt.lower()
            out[i] = [
                1.0 + low.count("risk"),
                1.0 + low.count("growth"),
                1.0 + low.count("supply"),
            ]
        return out


def test_filing_drift_lazy_prices_and_future_document_invariance() -> None:
    md = _make_md(20)
    idx = md.prices.index
    clock = DecisionClock(market_close="16:00", tz="America/New_York")

    doc_1 = TextDocument(
        doc_id="10q-1",
        published_at=pd.Timestamp("2025-01-06T20:00:00Z"),
        source="sec_edgar",
        title="AAPL Q3 10-Q",
        body="Item 1A. Risk Factors. Stable operations and normal supply chain conditions. Item 2. MD&A.",
        tickers=("AAPL",),
    )
    doc_2_identical = TextDocument(
        doc_id="10q-2",
        published_at=pd.Timestamp("2025-01-10T20:00:00Z"),
        source="sec_edgar",
        title="AAPL Q4 10-Q",
        body="Item 1A. Risk Factors. Stable operations and normal supply chain conditions. Item 2. MD&A.",
        tickers=("AAPL",),
    )
    doc_3_rewritten = TextDocument(
        doc_id="10k-3",
        published_at=pd.Timestamp(
            "2025-01-16T22:00:00Z"
        ),  # After 21:00 UTC close -> visible Jan 17!
        source="sec_edgar",
        title="AAPL 10-K",
        body=(
            "Item 1A. Risk Factors. Material adverse litigation, severe default exposure, "
            "unpredictable regulatory disruption and potential impairment loss. Item 2. MD&A."
        ),
        tickers=("AAPL",),
    )

    corpus = DocumentCorpus([doc_1, doc_2_identical, doc_3_rewritten])
    tf = FilingDriftTransformer(corpus=corpus, clock=clock)
    out = tf.transform(md)

    cos_df = out.features["filing_cosine_drift"]
    jac_df = out.features["filing_jaccard_drift"]
    unc_df = out.features["filing_uncertainty_shift"]
    age_df = out.features["filing_age_days"]

    # Before second filing -> NaN drift, finite age
    assert np.isnan(cos_df.loc[idx[2], "AAPL"])
    assert np.isfinite(age_df.loc[idx[2], "AAPL"])

    # Identical Risk Factors on Jan 10 -> zero cosine & Jaccard drift
    assert np.isclose(cos_df.loc[pd.Timestamp("2025-01-10"), "AAPL"], 0.0, atol=1e-12)
    assert np.isclose(jac_df.loc[pd.Timestamp("2025-01-10"), "AAPL"], 0.0, atol=1e-12)

    # Jan 16 22:00 UTC filing NOT visible on Jan 16, visible on Jan 17 with high drift & positive uncertainty shift
    assert np.isclose(cos_df.loc[pd.Timestamp("2025-01-16"), "AAPL"], 0.0, atol=1e-12)
    assert cos_df.loc[pd.Timestamp("2025-01-17"), "AAPL"] > 0.5
    assert jac_df.loc[pd.Timestamp("2025-01-17"), "AAPL"] > 0.5
    assert unc_df.loc[pd.Timestamp("2025-01-17"), "AAPL"] > 0.0

    # Future document perturbation invariance at cutoff Jan 14
    cutoff = pd.Timestamp("2025-01-14")
    corpus_no_future = DocumentCorpus([doc_1, doc_2_identical])
    out_no_future = FilingDriftTransformer(
        corpus=corpus_no_future, clock=clock
    ).transform(md)
    pd.testing.assert_frame_equal(
        cos_df.loc[:cutoff],
        out_no_future.features["filing_cosine_drift"].loc[:cutoff],
    )

    # Custom TextEmbedder protocol works cleanly
    out_emb = FilingDriftTransformer(
        corpus=corpus, clock=clock, embedder=_DummyEmbedder()
    ).transform(md)
    assert (
        out_emb.features["filing_cosine_drift"].loc[pd.Timestamp("2025-01-17"), "AAPL"]
        > 0.0
    )


def test_attention_disagreement_and_compressed_embeddings() -> None:
    md = _make_md(25)
    clock = DecisionClock(market_close="16:00", tz="America/New_York")

    # Baseline docs in early window + burst of disagreeing docs around Jan 22
    docs = [
        TextDocument(
            doc_id="base-1",
            published_at=pd.Timestamp("2025-01-06T15:00:00Z"),
            source="reuters",
            title="Steady quarter",
            body="Steady growth and strong profit margin.",
            tickers=("AAPL",),
            metadata={"sentiment": 0.2},
        ),
        TextDocument(
            doc_id="burst-news-1",
            published_at=pd.Timestamp("2025-01-21T14:00:00Z"),
            source="reuters",
            title="Strong beat",
            body="Record revenue growth and strong profit beat.",
            tickers=("AAPL",),
            metadata={"sentiment": 0.8},
        ),
        TextDocument(
            doc_id="burst-news-2",
            published_at=pd.Timestamp("2025-01-22T14:00:00Z"),
            source="reuters",
            title="Upgrade outlook",
            body="Analyst upgraded strong expansion.",
            tickers=("AAPL",),
            metadata={"sentiment": 0.8},
        ),
        TextDocument(
            doc_id="burst-social-1",
            published_at=pd.Timestamp("2025-01-22T16:00:00Z"),
            source="reddit",
            title="Bearish warning",
            body="Weak miss and downside plunge risk.",
            tickers=("AAPL",),
            metadata={"sentiment": -0.7},
        ),
        TextDocument(
            doc_id="agree-msft-1",
            published_at=pd.Timestamp("2025-01-22T14:00:00Z"),
            source="reuters",
            title="Cloud steady",
            body="Strong cloud growth.",
            tickers=("MSFT",),
            metadata={"sentiment": 0.5},
        ),
        TextDocument(
            doc_id="agree-msft-2",
            published_at=pd.Timestamp("2025-01-22T15:00:00Z"),
            source="reddit",
            title="Cloud bullish",
            body="Bullish cloud rally.",
            tickers=("MSFT",),
            metadata={"sentiment": 0.5},
        ),
    ]
    corpus = DocumentCorpus(docs)

    att_tf = AttentionAndDisagreementTransformer(
        corpus=corpus, clock=clock, window_days=5, baseline_days=20
    )
    out_att = att_tf.transform(md)
    jan22 = pd.Timestamp("2025-01-22")

    # AAPL attention spikes on Jan 22 and disagreement is high (0.8 vs -0.7 -> std = 0.75)
    assert out_att.features["abnormal_attention"].loc[jan22, "AAPL"] > 1.0
    assert np.isclose(
        out_att.features["sentiment_disagreement"].loc[jan22, "AAPL"], 0.75
    )
    # MSFT sources agree (0.5 vs 0.5) -> disagreement == 0.0
    assert np.isclose(
        out_att.features["sentiment_disagreement"].loc[jan22, "MSFT"], 0.0
    )

    # CompressedEmbeddingTransformer: fold-fitted TF-IDF + PCA
    train_md = md.slice_time(pd.Timestamp("2025-01-23"))
    test_md = MarketData(prices=md.prices.iloc[14:])

    comp_tf = CompressedEmbeddingTransformer(
        corpus=corpus, n_components=2, lookback_days=7, clock=clock
    )
    with pytest.raises(UnfittedTransformerError):
        comp_tf.transform(test_md)

    out_tr = comp_tf.fit_transform(train_md)
    out_te = comp_tf.transform(test_md)
    assert "text_emb_pc0" in out_tr.features
    assert "text_emb_pc1" in out_te.features
    assert out_te.features["text_emb_pc0"].notna().all().all()
