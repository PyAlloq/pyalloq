"""Positioning and institutional flow transformers: CFTC COT, Short Interest, 13F, ETF, Insiders."""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from zoneinfo import ZoneInfo

import pandas as pd
from pyalloq_core.clock import DecisionClock
from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureMeta, FeatureRole, FeatureScope

from pyalloq_features.aligners.pit import PointInTimeAligner
from pyalloq_features.core.base import BaseFeatureTransformer


def _infer_cot_friday_release(obs_series: pd.Series) -> pd.Series:
    """Map Tuesday CFTC COT snapshot dates to Friday 15:30 America/New_York UTC releases."""
    ny_tz = ZoneInfo("America/New_York")
    out: list[pd.Timestamp] = []
    for raw_d in obs_series:
        ts = pd.Timestamp(raw_d)
        days_to_fri = (4 - ts.weekday()) % 7
        if days_to_fri == 0:
            days_to_fri = 7
        fri_date = (ts + pd.Timedelta(days=days_to_fri)).date()
        local_dt = dt.datetime(
            fri_date.year, fri_date.month, fri_date.day, 15, 30, tzinfo=ny_tz
        )
        out.append(pd.Timestamp(local_dt.astimezone(dt.UTC)))
    return pd.Series(out, index=obs_series.index)


class COTPositioningTransformer(BaseFeatureTransformer):
    """Point-in-Time CFTC Commitment of Traders (COT) Positioning Transformer.

    Computes ``net_spec_pct``, ``cta_vs_comm_spread``, causal 3Y ``cot_index_3y``,
    and paired ``*_age_days`` staleness, enforcing Friday 15:30 ET release lag
    when ``release_timestamp`` is omitted.
    """

    role = FeatureRole.RISK
    requires_fit = False
    requires = ()

    def __init__(
        self,
        cot_df: pd.DataFrame,
        *,
        ticker_col: str | None = None,
        obs_date_col: str = "observation_date",
        release_col: str = "release_timestamp",
        infer_friday_release: bool = True,
        cot_index_window: int = 756,
        clock: DecisionClock | None = None,
        prefix: str = "cot_",
        emit_age: bool = True,
        eps: float = 1e-8,
    ) -> None:
        req = {
            obs_date_col,
            "noncomm_long",
            "noncomm_short",
            "comm_long",
            "comm_short",
            "open_interest",
        }
        if ticker_col is not None:
            req.add(ticker_col)
        missing = req - set(cot_df.columns)
        if missing:
            raise ValueError(f"cot_df is missing required columns: {sorted(missing)}")

        df = cot_df.copy()
        if release_col not in df.columns:
            if not infer_friday_release:
                raise ValueError(
                    f"cot_df missing '{release_col}' and infer_friday_release=False."
                )
            df[release_col] = _infer_cot_friday_release(df[obs_date_col])

        oi = df["open_interest"].astype(float).clip(lower=eps)
        df["net_spec_pct"] = (
            df["noncomm_long"].astype(float) - df["noncomm_short"].astype(float)
        ) / oi
        net_comm_pct = (
            df["comm_long"].astype(float) - df["comm_short"].astype(float)
        ) / oi
        df["cta_vs_comm_spread"] = df["net_spec_pct"] - net_comm_pct

        self.cot_df = df
        self.ticker_col = ticker_col
        self.obs_date_col = obs_date_col
        self.release_col = release_col
        self.cot_index_window = max(10, int(cot_index_window))
        self.clock = clock or DecisionClock()
        self.prefix = prefix
        self.emit_age = bool(emit_age)
        self.eps = max(1e-12, float(eps))
        self.scope = (
            FeatureScope.ASSET if ticker_col is not None else FeatureScope.MACRO
        )

        if self.ticker_col is not None:
            produced = [
                f"{self.prefix}net_spec_pct",
                f"{self.prefix}cta_vs_comm_spread",
                f"{self.prefix}index_3y",
            ]
            if self.emit_age:
                produced.extend(
                    [
                        f"{self.prefix}net_spec_pct_age_days",
                        f"{self.prefix}cta_vs_comm_spread_age_days",
                    ]
                )
        else:
            base = f"{self.prefix}positioning"
            produced = [base]
            if self.emit_age:
                produced.append(f"{base}_age_days")
        self.produces = tuple(produced)

    def transform(self, data: MarketData) -> MarketData:
        min_p = max(5, min(self.cot_index_window // 4, 20))
        if self.ticker_col is not None:
            aligner = PointInTimeAligner(
                self.cot_df,
                value_cols=["net_spec_pct", "cta_vs_comm_spread"],
                release_col=self.release_col,
                obs_date_col=self.obs_date_col,
                ticker_col=self.ticker_col,
                clock=self.clock,
                prefix=self.prefix,
                emit_age=self.emit_age,
                role=FeatureRole.RISK,
                source="cftc_cot",
                frequency="weekly",
            )
            aligned_md = aligner.transform(data)
            net_df = aligned_md.features[f"{self.prefix}net_spec_pct"]
            r_min = net_df.rolling(
                window=self.cot_index_window, min_periods=min_p
            ).min()
            r_max = net_df.rolling(
                window=self.cot_index_window, min_periods=min_p
            ).max()
            cot_idx = ((net_df - r_min) / (r_max - r_min + self.eps)).clip(0.0, 1.0)
            idx_key = f"{self.prefix}index_3y"
            age_key = f"{self.prefix}net_spec_pct_age_days" if self.emit_age else None
            return self._attach(
                aligned_md,
                features={idx_key: cot_idx},
                metadata={
                    idx_key: FeatureMeta(
                        name=idx_key,
                        scope=FeatureScope.ASSET,
                        role=FeatureRole.RISK,
                        source="cftc_cot",
                        frequency="weekly",
                        is_causal=True,
                        requires_fit=False,
                        staleness_key=age_key,
                    )
                },
            )

        base = f"{self.prefix}positioning"
        aligner = PointInTimeAligner(
            self.cot_df,
            value_cols=["net_spec_pct", "cta_vs_comm_spread"],
            release_col=self.release_col,
            obs_date_col=self.obs_date_col,
            ticker_col=None,
            clock=self.clock,
            out_name=base,
            emit_age=self.emit_age,
            role=FeatureRole.RISK,
            source="cftc_cot",
            frequency="weekly",
        )
        aligned_md = aligner.transform(data)
        macro_df = aligned_md.features[base].copy()
        net_s = macro_df["net_spec_pct"]
        r_min_s = net_s.rolling(window=self.cot_index_window, min_periods=min_p).min()
        r_max_s = net_s.rolling(window=self.cot_index_window, min_periods=min_p).max()
        macro_df["cot_index_3y"] = (
            (net_s - r_min_s) / (r_max_s - r_min_s + self.eps)
        ).clip(0.0, 1.0)
        return self._attach(
            aligned_md,
            features={base: macro_df},
            metadata={base: aligned_md.feature_metadata[base]},
        )


class CrowdingAndFlowTransformer(BaseFeatureTransformer):
    """PIT Institutional Crowding & Flow signals (Short Interest, Borrow Fee, 13F, ETF, Insiders)."""

    DEFAULT_COLS: tuple[str, ...] = (
        "short_interest_pct",
        "days_to_cover",
        "borrow_fee",
        "inst_hhi_13f",
        "etf_flow_pct",
        "insider_net_buys",
    )
    scope = FeatureScope.ASSET
    role = FeatureRole.RISK
    requires_fit = False
    requires = ()

    def __init__(
        self,
        flow_df: pd.DataFrame,
        value_cols: Sequence[str] | None = None,
        *,
        ticker_col: str = "ticker",
        obs_date_col: str = "observation_date",
        release_col: str = "release_timestamp",
        clock: DecisionClock | None = None,
        zscore_window: int = 63,
        prefix: str = "flow_",
        emit_age: bool = True,
        max_staleness_days: float | None = None,
        eps: float = 1e-8,
    ) -> None:
        self.flow_df = flow_df.copy()
        if value_cols is not None:
            cols = tuple(value_cols)
        else:
            cols = tuple(c for c in self.DEFAULT_COLS if c in self.flow_df.columns)
        if not cols:
            raise ValueError(
                "CrowdingAndFlowTransformer found no matching value columns in flow_df."
            )
        self.value_cols = cols
        self.ticker_col = ticker_col
        self.obs_date_col = obs_date_col
        self.release_col = release_col
        self.clock = clock or DecisionClock()
        self.zscore_window = max(5, int(zscore_window))
        self.prefix = prefix
        self.emit_age = bool(emit_age)
        self.max_staleness_days = max_staleness_days
        self.eps = max(1e-12, float(eps))

        produced: list[str] = []
        for c in self.value_cols:
            base = f"{self.prefix}{c}"
            produced.append(base)
            produced.append(f"{base}_z")
            if self.emit_age:
                produced.append(f"{base}_age_days")
        self.produces = tuple(produced)

    def transform(self, data: MarketData) -> MarketData:
        aligner = PointInTimeAligner(
            self.flow_df,
            value_cols=self.value_cols,
            release_col=self.release_col,
            obs_date_col=self.obs_date_col,
            ticker_col=self.ticker_col,
            clock=self.clock,
            prefix=self.prefix,
            emit_age=self.emit_age,
            max_staleness_days=self.max_staleness_days,
            role=FeatureRole.RISK,
            source="positioning_flow",
            frequency="irregular",
        )
        aligned_md = aligner.transform(data)
        min_p = max(3, self.zscore_window // 3)
        z_features: dict[str, pd.DataFrame] = {}
        z_meta: dict[str, FeatureMeta] = {}

        for c in self.value_cols:
            base = f"{self.prefix}{c}"
            df = aligned_md.features[base]
            mu = df.rolling(window=self.zscore_window, min_periods=min_p).mean()
            sd = df.rolling(window=self.zscore_window, min_periods=min_p).std()
            z_key = f"{base}_z"
            z_features[z_key] = ((df - mu) / (sd + self.eps)).clip(-5.0, 5.0)
            z_meta[z_key] = FeatureMeta(
                name=z_key,
                scope=FeatureScope.ASSET,
                role=FeatureRole.RISK,
                source="positioning_flow",
                frequency="irregular",
                is_causal=True,
                requires_fit=False,
                staleness_key=f"{base}_age_days" if self.emit_age else None,
            )

        return self._attach(aligned_md, features=z_features, metadata=z_meta)


__all__ = ["COTPositioningTransformer", "CrowdingAndFlowTransformer"]
