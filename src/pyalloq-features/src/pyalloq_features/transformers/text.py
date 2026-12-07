"""Unstructured text, filing drift ('Lazy Prices'), attention & disagreement transformers."""

from __future__ import annotations

import datetime as dt
import math
import re
from collections import Counter
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd
from pyalloq_core.clock import DecisionClock
from pyalloq_core.data import MarketData
from pyalloq_core.documents import DocumentCorpus, TextDocument
from pyalloq_core.features import FeatureMeta, FeatureRole, FeatureScope
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer

from pyalloq_features.core.base import BaseFeatureTransformer
from pyalloq_features.core.context import ComputeContext

_TOKEN_RE = re.compile(r"[a-z]{2,}")

_UNCERTAINTY_WORDS: frozenset[str] = frozenset(
    {
        "uncertain",
        "uncertainty",
        "risk",
        "risks",
        "may",
        "might",
        "could",
        "potential",
        "potentially",
        "adverse",
        "adversely",
        "litigation",
        "lawsuit",
        "impairment",
        "volatility",
        "default",
        "shortage",
        "disruption",
        "contingent",
        "exposure",
        "unknown",
        "unpredictable",
        "warning",
        "decline",
        "loss",
    }
)

_POS_WORDS: frozenset[str] = frozenset(
    {
        "beat",
        "beats",
        "growth",
        "surge",
        "surged",
        "upgrade",
        "upgraded",
        "outperform",
        "strong",
        "stronger",
        "profit",
        "profitable",
        "record",
        "expand",
        "expanding",
        "bullish",
        "gain",
        "gains",
        "rally",
        "upside",
    }
)

_NEG_WORDS: frozenset[str] = frozenset(
    {
        "miss",
        "missed",
        "decline",
        "declined",
        "downgrade",
        "downgraded",
        "underperform",
        "weak",
        "weaker",
        "loss",
        "losses",
        "drop",
        "dropped",
        "plunge",
        "bearish",
        "risk",
        "warning",
        "cut",
        "cuts",
        "downside",
    }
)


@runtime_checkable
class TextEmbedder(Protocol):
    """Protocol for pluggable dense text embedders (e.g., FinBERT, sentence-transformers)."""

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return a 2D float array of shape ``(len(texts), embed_dim)``."""


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _lexicon_sentiment(doc: TextDocument, meta_key: str) -> float:
    if meta_key in doc.metadata:
        try:
            val = float(doc.metadata[meta_key])
            if math.isfinite(val):
                return float(np.clip(val, -1.0, 1.0))
        except (TypeError, ValueError):
            pass
    tokens = _tokenize(f"{doc.title} {doc.body}")
    if not tokens:
        return 0.0
    pos = sum(1 for tok in tokens if tok in _POS_WORDS)
    neg = sum(1 for tok in tokens if tok in _NEG_WORDS)
    total = pos + neg
    if total == 0:
        return 0.0
    return float((pos - neg) / float(total))


def _resolve_corpus(
    data: MarketData, explicit: DocumentCorpus | None
) -> DocumentCorpus:
    if explicit is not None:
        return explicit
    attached = getattr(data, "corpus", None)
    if isinstance(attached, DocumentCorpus):
        return attached
    return DocumentCorpus()


def _docs_by_ticker(
    corpus: DocumentCorpus,
    assets: Sequence[str],
    sources_filter: frozenset[str] | None = None,
) -> dict[str, list[TextDocument]]:
    asset_set = set(assets)
    by_ticker: dict[str, list[TextDocument]] = {a: [] for a in assets}
    for doc in corpus:
        if sources_filter is not None and doc.source.lower() not in sources_filter:
            continue
        for t in doc.tickers:
            if t in asset_set:
                by_ticker[t].append(doc)
    return by_ticker


class FilingDriftTransformer(BaseFeatureTransformer):
    """'Lazy Prices' 10-K/10-Q Risk-Factor Drift Transformer over ``DocumentCorpus``.

    Compares consecutive causally visible filings per ticker using pairwise
    cosine distance (token-frequency or pluggable :class:`TextEmbedder`),
    Jaccard token drift, uncertainty-word shift, and ``filing_age_days``.
    Zero global vocabulary look-ahead.
    """

    scope = FeatureScope.ASSET
    role = FeatureRole.ALPHA
    requires_fit = False
    requires = ()

    def __init__(
        self,
        corpus: DocumentCorpus | None = None,
        *,
        clock: DecisionClock | None = None,
        filing_sources: Sequence[str] | None = None,
        section_regex: str | None = (
            r"(?is)item\s+1a[\.\:\-\s]+risk\s+factors(.*?)(?:item\s+1b|item\s+2|$)"
        ),
        embedder: TextEmbedder | None = None,
        prefix: str = "filing_",
        emit_age: bool = True,
    ) -> None:
        self.corpus = corpus
        self.clock = clock or DecisionClock()
        self.filing_sources = (
            frozenset(s.lower() for s in filing_sources)
            if filing_sources is not None
            else None
        )
        self._section_re = re.compile(section_regex) if section_regex else None
        self.embedder = embedder
        self.prefix = prefix
        self.emit_age = bool(emit_age)

        produced = [
            f"{self.prefix}cosine_drift",
            f"{self.prefix}jaccard_drift",
            f"{self.prefix}uncertainty_shift",
        ]
        if self.emit_age:
            produced.append(f"{self.prefix}age_days")
        self.produces = tuple(produced)

    def _extract_section(self, doc: TextDocument) -> str:
        full_text = f"{doc.title}\n{doc.body}"
        if self._section_re is not None:
            match = self._section_re.search(full_text)
            if match is not None:
                captured = match.group(1) if match.lastindex else match.group(0)
                if captured.strip():
                    return captured.strip()
        return full_text.strip()

    def _pairwise_drift(
        self,
        prev_doc: TextDocument,
        curr_doc: TextDocument,
    ) -> tuple[float, float, float]:
        prev_txt = self._extract_section(prev_doc)
        curr_txt = self._extract_section(curr_doc)

        prev_toks = _tokenize(prev_txt)
        curr_toks = _tokenize(curr_txt)

        if self.embedder is not None:
            vecs = np.asarray(
                self.embedder.embed([prev_txt, curr_txt]), dtype=np.float64
            )
            n0 = float(np.linalg.norm(vecs[0]))
            n1 = float(np.linalg.norm(vecs[1]))
            cos_sim = (
                float(np.dot(vecs[0], vecs[1]) / (n0 * n1))
                if n0 > 1e-12 and n1 > 1e-12
                else 0.0
            )
            cos_drift = float(np.clip(1.0 - cos_sim, 0.0, 2.0))
        else:
            c0 = Counter(prev_toks)
            c1 = Counter(curr_toks)
            if not c0 or not c1:
                cos_drift = 1.0 if (c0 or c1) else 0.0
            else:
                dot = float(sum(c0[w] * c1[w] for w in c0.keys() & c1.keys()))
                norm0 = math.sqrt(float(sum(v * v for v in c0.values())))
                norm1 = math.sqrt(float(sum(v * v for v in c1.values())))
                cos_sim = dot / (norm0 * norm1) if norm0 > 0.0 and norm1 > 0.0 else 0.0
                cos_drift = float(np.clip(1.0 - cos_sim, 0.0, 1.0))

        s0, s1 = set(prev_toks), set(curr_toks)
        union_len = len(s0 | s1)
        jaccard_drift = 1.0 - float(len(s0 & s1) / union_len) if union_len > 0 else 0.0

        u0 = (
            sum(1 for t in prev_toks if t in _UNCERTAINTY_WORDS) / float(len(prev_toks))
            if prev_toks
            else 0.0
        )
        u1 = (
            sum(1 for t in curr_toks if t in _UNCERTAINTY_WORDS) / float(len(curr_toks))
            if curr_toks
            else 0.0
        )
        unc_shift = float(u1 - u0)
        return cos_drift, jaccard_drift, unc_shift

    def transform(self, data: MarketData) -> MarketData:
        idx = data.prices.index
        assets = list(data.prices.columns)
        t_len, n_assets = len(idx), len(assets)
        decision_times = [self.clock.resolve_decision_time(ts) for ts in idx]

        corpus = _resolve_corpus(data, self.corpus)
        by_ticker = _docs_by_ticker(corpus, assets, self.filing_sources)

        cos_mat = np.full((t_len, n_assets), np.nan, dtype=np.float64)
        jac_mat = np.full((t_len, n_assets), np.nan, dtype=np.float64)
        unc_mat = np.full((t_len, n_assets), np.nan, dtype=np.float64)
        age_mat = np.full((t_len, n_assets), np.nan, dtype=np.float64)
        pair_cache: dict[tuple[str, str], tuple[float, float, float]] = {}

        for j, ticker in enumerate(assets):
            docs = by_ticker[ticker]
            if not docs:
                continue
            ptr = 0
            n_docs = len(docs)
            prev_doc: TextDocument | None = None
            curr_doc: TextDocument | None = None

            for t_idx, dec_ts in enumerate(decision_times):
                while ptr < n_docs and self.clock.is_visible(
                    docs[ptr].published_at, dec_ts
                ):
                    prev_doc = curr_doc
                    curr_doc = docs[ptr]
                    ptr += 1

                if curr_doc is not None:
                    age_mat[t_idx, j] = max(
                        0.0, (dec_ts - curr_doc.published_at).total_seconds() / 86400.0
                    )
                    if prev_doc is not None:
                        ck = (prev_doc.doc_id, curr_doc.doc_id)
                        if ck not in pair_cache:
                            pair_cache[ck] = self._pairwise_drift(prev_doc, curr_doc)
                        cd, jd, us = pair_cache[ck]
                        cos_mat[t_idx, j] = cd
                        jac_mat[t_idx, j] = jd
                        unc_mat[t_idx, j] = us

        k_cos = f"{self.prefix}cosine_drift"
        k_jac = f"{self.prefix}jaccard_drift"
        k_unc = f"{self.prefix}uncertainty_shift"
        k_age = f"{self.prefix}age_days" if self.emit_age else None

        out_features = {
            k_cos: pd.DataFrame(cos_mat, index=idx, columns=assets, dtype=np.float64),
            k_jac: pd.DataFrame(jac_mat, index=idx, columns=assets, dtype=np.float64),
            k_unc: pd.DataFrame(unc_mat, index=idx, columns=assets, dtype=np.float64),
        }
        out_meta: dict[str, FeatureMeta] = {
            k: FeatureMeta(
                name=k,
                scope=FeatureScope.ASSET,
                role=FeatureRole.ALPHA,
                source="sec_edgar_corpus",
                frequency="quarterly",
                is_causal=True,
                requires_fit=False,
                staleness_key=k_age,
            )
            for k in (k_cos, k_jac, k_unc)
        }
        if k_age is not None:
            out_features[k_age] = pd.DataFrame(
                age_mat, index=idx, columns=assets, dtype=np.float64
            )
            out_meta[k_age] = FeatureMeta(
                name=k_age,
                scope=FeatureScope.ASSET,
                role=FeatureRole.STALENESS,
                source="sec_edgar_corpus",
                frequency="quarterly",
                is_causal=True,
                requires_fit=False,
            )

        return self._attach(data, features=out_features, metadata=out_meta)


class AttentionAndDisagreementTransformer(BaseFeatureTransformer):
    """Causal Abnormal Mention Velocity & Cross-Source Sentiment Disagreement.

    Reads ``DocumentCorpus`` strictly at ``published_at + lag <= decision_ts`` to
    produce ``abnormal_attention``, ``text_sentiment``, and
    ``sentiment_disagreement`` (dispersion across distinct ``doc.source`` buckets).
    """

    scope = FeatureScope.ASSET
    role = FeatureRole.REGIME
    requires_fit = False
    requires = ()

    def __init__(
        self,
        corpus: DocumentCorpus | None = None,
        *,
        clock: DecisionClock | None = None,
        window_days: int = 7,
        baseline_days: int = 60,
        sentiment_meta_key: str = "sentiment",
        prefix: str = "",
        eps: float = 1e-6,
    ) -> None:
        self.corpus = corpus
        self.clock = clock or DecisionClock()
        self.window_days = max(1, int(window_days))
        self.baseline_days = max(self.window_days + 1, int(baseline_days))
        self.sentiment_meta_key = sentiment_meta_key
        self.prefix = prefix
        self.eps = max(1e-12, float(eps))

        self.produces = (
            f"{self.prefix}abnormal_attention",
            f"{self.prefix}text_sentiment",
            f"{self.prefix}sentiment_disagreement",
        )

    def transform(self, data: MarketData) -> MarketData:
        idx = data.prices.index
        assets = list(data.prices.columns)
        t_len, n_assets = len(idx), len(assets)
        decision_times = [self.clock.resolve_decision_time(ts) for ts in idx]

        corpus = _resolve_corpus(data, self.corpus)
        by_ticker = _docs_by_ticker(corpus, assets)

        att_mat = np.zeros((t_len, n_assets), dtype=np.float64)
        sent_mat = np.zeros((t_len, n_assets), dtype=np.float64)
        disp_mat = np.zeros((t_len, n_assets), dtype=np.float64)

        win_delta = dt.timedelta(days=self.window_days)
        base_delta = dt.timedelta(days=self.baseline_days)
        prior_span = float(max(1, self.baseline_days - self.window_days))
        rate_scale = float(self.window_days) / prior_span

        for j, ticker in enumerate(assets):
            docs = by_ticker[ticker]
            if not docs:
                continue
            doc_sents = [_lexicon_sentiment(d, self.sentiment_meta_key) for d in docs]
            ptr = 0
            n_docs = len(docs)

            for t_idx, dec_ts in enumerate(decision_times):
                while ptr < n_docs and self.clock.is_visible(
                    docs[ptr].published_at, dec_ts
                ):
                    ptr += 1

                if ptr == 0:
                    continue

                win_start = dec_ts - win_delta
                base_start = dec_ts - base_delta

                recent_sents: list[float] = []
                by_source: dict[str, list[float]] = {}
                n_prior = 0

                for d_i in range(ptr - 1, -1, -1):
                    d_obj = docs[d_i]
                    if d_obj.published_at < base_start:
                        break
                    if d_obj.published_at >= win_start:
                        s_val = doc_sents[d_i]
                        recent_sents.append(s_val)
                        by_source.setdefault(d_obj.source, []).append(s_val)
                    else:
                        n_prior += 1

                n_recent = len(recent_sents)
                expected = float(n_prior) * rate_scale
                att_mat[t_idx, j] = (float(n_recent) - expected) / (
                    math.sqrt(expected + 1.0) + self.eps
                )
                if n_recent > 0:
                    sent_mat[t_idx, j] = float(np.mean(recent_sents))
                if len(by_source) >= 2:
                    src_means = [float(np.mean(vs)) for vs in by_source.values()]
                    disp_mat[t_idx, j] = float(np.std(src_means, ddof=0))
                elif n_recent >= 2:
                    disp_mat[t_idx, j] = float(np.std(recent_sents, ddof=0))

        k_att = f"{self.prefix}abnormal_attention"
        k_sent = f"{self.prefix}text_sentiment"
        k_disp = f"{self.prefix}sentiment_disagreement"
        return self._attach(
            data,
            features={
                k_att: pd.DataFrame(
                    att_mat, index=idx, columns=assets, dtype=np.float64
                ),
                k_sent: pd.DataFrame(
                    sent_mat, index=idx, columns=assets, dtype=np.float64
                ),
                k_disp: pd.DataFrame(
                    disp_mat, index=idx, columns=assets, dtype=np.float64
                ),
            },
        )


class CompressedEmbeddingTransformer(BaseFeatureTransformer):
    """Fold-fitted PCA-compressed document embedding covariates for DL/RL consumers."""

    scope = FeatureScope.ASSET
    role = FeatureRole.CONTEXT
    requires_fit = True
    requires = ()

    def __init__(
        self,
        corpus: DocumentCorpus | None = None,
        *,
        embedder: TextEmbedder | None = None,
        n_components: int = 4,
        lookback_days: int = 14,
        half_life_days: float = 5.0,
        clock: DecisionClock | None = None,
        max_vocab: int = 256,
        prefix: str = "text_emb_",
    ) -> None:
        self.corpus = corpus
        self.embedder = embedder
        self.n_components = max(1, int(n_components))
        self.lookback_days = max(1, int(lookback_days))
        self.half_life_days = max(0.5, float(half_life_days))
        self.clock = clock or DecisionClock()
        self.max_vocab = max(8, int(max_vocab))
        self.prefix = prefix

        self.is_fitted = False
        self.produces = tuple(f"{self.prefix}pc{i}" for i in range(self.n_components))
        self.vectorizer_: TfidfVectorizer | None = None
        self.pca_mean_: np.ndarray | None = None
        self.pca_components_: np.ndarray | None = None
        self.embed_dim_: int = 0

    def _encode_docs(
        self,
        docs: Sequence[TextDocument],
        *,
        fit_vectorizer: bool,
    ) -> np.ndarray:
        if not docs:
            return np.zeros((0, max(1, self.embed_dim_)), dtype=np.float64)
        texts = [f"{d.title} {d.body}" for d in docs]
        if self.embedder is not None:
            embs = np.asarray(self.embedder.embed(texts), dtype=np.float64)
            self.embed_dim_ = int(embs.shape[1]) if embs.ndim == 2 else 1
            return embs
        if fit_vectorizer:
            vec = TfidfVectorizer(max_features=self.max_vocab)
            try:
                mat = vec.fit_transform(texts).toarray()
            except ValueError:
                self.vectorizer_ = None
                self.embed_dim_ = 1
                return np.zeros((len(docs), 1), dtype=np.float64)
            self.vectorizer_ = vec
            self.embed_dim_ = int(mat.shape[1])
            return np.asarray(mat, dtype=np.float64)
        if self.vectorizer_ is None:
            return np.zeros((len(docs), max(1, self.embed_dim_)), dtype=np.float64)
        return np.asarray(self.vectorizer_.transform(texts).toarray(), dtype=np.float64)

    def _aggregate_decayed_embeddings(
        self,
        data: MarketData,
        corpus: DocumentCorpus,
        *,
        fit_vectorizer: bool,
    ) -> np.ndarray:
        idx = data.prices.index
        assets = list(data.prices.columns)
        t_len, n_assets = len(idx), len(assets)
        decision_times = [self.clock.resolve_decision_time(ts) for ts in idx]

        if fit_vectorizer and len(decision_times) > 0:
            visible_corpus = corpus.filter_before(decision_times[-1], clock=self.clock)
            all_docs = list(visible_corpus.documents)
        else:
            all_docs = list(corpus.documents)

        doc_embs = self._encode_docs(all_docs, fit_vectorizer=fit_vectorizer)
        d_emb = (
            doc_embs.shape[1]
            if doc_embs.ndim == 2 and len(doc_embs) > 0
            else max(1, self.embed_dim_)
        )
        emb_by_id = {d.doc_id: doc_embs[i] for i, d in enumerate(all_docs)}

        by_ticker = _docs_by_ticker(DocumentCorpus(all_docs), assets)
        out_cube = np.zeros((t_len, n_assets, d_emb), dtype=np.float64)
        lb_delta = dt.timedelta(days=self.lookback_days)
        ln2 = math.log(2.0)

        for j, ticker in enumerate(assets):
            docs = by_ticker[ticker]
            if not docs:
                continue
            ptr = 0
            n_docs = len(docs)
            for t_idx, dec_ts in enumerate(decision_times):
                while ptr < n_docs and self.clock.is_visible(
                    docs[ptr].published_at, dec_ts
                ):
                    ptr += 1
                if ptr == 0:
                    continue
                min_ts = dec_ts - lb_delta
                acc = np.zeros(d_emb, dtype=np.float64)
                w_sum = 0.0
                for d_i in range(ptr - 1, -1, -1):
                    d_obj = docs[d_i]
                    if d_obj.published_at < min_ts:
                        break
                    age_d = max(
                        0.0, (dec_ts - d_obj.published_at).total_seconds() / 86400.0
                    )
                    w = math.exp(-ln2 * age_d / self.half_life_days)
                    acc += w * emb_by_id[d_obj.doc_id]
                    w_sum += w
                if w_sum > 1e-12:
                    out_cube[t_idx, j] = acc / w_sum

        return out_cube

    def fit(
        self,
        data: MarketData,
        *,
        context: ComputeContext | None = None,
    ) -> CompressedEmbeddingTransformer:
        corpus = _resolve_corpus(data, self.corpus)
        cube = self._aggregate_decayed_embeddings(data, corpus, fit_vectorizer=True)
        d_emb = cube.shape[2]
        flat = cube.reshape(-1, d_emb)
        non_zero = flat[np.linalg.norm(flat, axis=1) > 1e-12]

        k_eff = min(self.n_components, d_emb, max(1, len(non_zero)))
        if len(non_zero) >= 2 and d_emb >= 1:
            pca = PCA(n_components=k_eff, random_state=42)
            pca.fit(non_zero)
            comp = np.zeros((self.n_components, d_emb), dtype=np.float64)
            comp[:k_eff] = pca.components_
            self.pca_mean_ = pca.mean_.astype(np.float64)
            self.pca_components_ = comp
        else:
            self.pca_mean_ = np.zeros(d_emb, dtype=np.float64)
            comp = np.zeros((self.n_components, d_emb), dtype=np.float64)
            diag_k = min(self.n_components, d_emb)
            comp[:diag_k, :diag_k] = np.eye(diag_k, dtype=np.float64)
            self.pca_components_ = comp

        self.is_fitted = True
        return self

    def transform(self, data: MarketData) -> MarketData:
        self._check_is_fitted()
        assert self.pca_mean_ is not None and self.pca_components_ is not None

        corpus = _resolve_corpus(data, self.corpus)
        cube = self._aggregate_decayed_embeddings(data, corpus, fit_vectorizer=False)
        t_len, n_assets, d_emb = cube.shape
        flat = cube.reshape(-1, d_emb)
        # Keep zero rows at 0.0 when no documents were visible
        has_doc = np.linalg.norm(flat, axis=1) > 1e-12
        proj = np.zeros((len(flat), self.n_components), dtype=np.float64)
        if np.any(has_doc):
            proj[has_doc] = (flat[has_doc] - self.pca_mean_) @ self.pca_components_.T

        proj_3d = proj.reshape(t_len, n_assets, self.n_components)
        idx = data.prices.index
        assets = list(data.prices.columns)
        out_features = {
            f"{self.prefix}pc{i}": pd.DataFrame(
                proj_3d[:, :, i], index=idx, columns=assets, dtype=np.float64
            )
            for i in range(self.n_components)
        }
        return self._attach(data, features=out_features)


__all__ = [
    "AttentionAndDisagreementTransformer",
    "CompressedEmbeddingTransformer",
    "FilingDriftTransformer",
    "TextEmbedder",
]
