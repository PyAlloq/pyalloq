"""Fundamentals (SEC EDGAR acceptance-dated ratios, SUE, revisions) & Event-Decay transformers."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd
from pyalloq_core.clock import DecisionClock
from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureRole, FeatureScope

from pyalloq_features.aligners.pit import EventScheduleAligner, PointInTimeAligner
from pyalloq_features.core.base import BaseFeatureTransformer


class FundamentalQualityValueTransformer(BaseFeatureTransformer):
    """PIT Fundamental Quality, Valuation & Earnings Dynamics aligned on UTC acceptanceDateTime.

    Automatically derives any available metrics from the supplied filings/estimates table:
    - ``fcf_yield``: ``fcf / market_cap``
    - ``accruals``: ``(net_income - operating_cf) / total_assets``
    - ``gross_profitability``: ``(revenue - cogs) / total_assets``
    - ``altman_z``: 5-factor Altman Z-score
    - ``sue``: Standardized Unexpected Earnings ``(eps_actual - eps_consensus) / eps_std``
    - ``revision_breadth``: ``(rev_up - rev_down) / (rev_up + rev_down + rev_unchanged)``
    - ``analyst_dispersion``: ``eps_std / |eps_consensus|``
    """

    scope = FeatureScope.ASSET
    role = FeatureRole.ALPHA
    requires_fit = False
    requires = ()

    def __init__(
        self,
        filings_df: pd.DataFrame,
        *,
        ticker_col: str = "ticker",
        obs_date_col: str = "fiscal_period_end",
        release_col: str = "acceptance_datetime",
        clock: DecisionClock | None = None,
        prefix: str = "fund_",
        emit_age: bool = True,
        emit_revision_delta: bool = True,
        max_staleness_days: float | None = 180.0,
        eps: float = 1e-8,
    ) -> None:
        for col in (ticker_col, obs_date_col, release_col):
            if col not in filings_df.columns:
                raise ValueError(f"filings_df missing required column '{col}'.")

        df = filings_df.copy()
        eps_v = max(1e-12, float(eps))
        derived: list[str] = []

        if {"fcf", "market_cap"}.issubset(df.columns):
            df["fcf_yield"] = df["fcf"].astype(float) / (
                df["market_cap"].astype(float).clip(lower=eps_v)
            )
            derived.append("fcf_yield")

        if {"net_income", "operating_cf", "total_assets"}.issubset(df.columns):
            df["accruals"] = (
                df["net_income"].astype(float) - df["operating_cf"].astype(float)
            ) / df["total_assets"].astype(float).clip(lower=eps_v)
            derived.append("accruals")

        if {"revenue", "cogs", "total_assets"}.issubset(df.columns):
            df["gross_profitability"] = (
                df["revenue"].astype(float) - df["cogs"].astype(float)
            ) / df["total_assets"].astype(float).clip(lower=eps_v)
            derived.append("gross_profitability")

        if {
            "working_capital",
            "retained_earnings",
            "ebit",
            "market_cap",
            "total_liabilities",
            "revenue",
            "total_assets",
        }.issubset(df.columns):
            ta = df["total_assets"].astype(float).clip(lower=eps_v)
            tl = df["total_liabilities"].astype(float).clip(lower=eps_v)
            df["altman_z"] = (
                1.2 * (df["working_capital"].astype(float) / ta)
                + 1.4 * (df["retained_earnings"].astype(float) / ta)
                + 3.3 * (df["ebit"].astype(float) / ta)
                + 0.6 * (df["market_cap"].astype(float) / tl)
                + 1.0 * (df["revenue"].astype(float) / ta)
            )
            derived.append("altman_z")

        if {"eps_actual", "eps_consensus", "eps_std"}.issubset(df.columns):
            df["sue"] = (
                df["eps_actual"].astype(float) - df["eps_consensus"].astype(float)
            ) / (df["eps_std"].astype(float).abs() + eps_v)
            derived.append("sue")

        if {"rev_up", "rev_down"}.issubset(df.columns):
            unch = (
                df["rev_unchanged"].astype(float)
                if "rev_unchanged" in df.columns
                else 0.0
            )
            denom = (
                df["rev_up"].astype(float) + df["rev_down"].astype(float) + unch + eps_v
            )
            df["revision_breadth"] = (
                df["rev_up"].astype(float) - df["rev_down"].astype(float)
            ) / denom
            derived.append("revision_breadth")

        if {"eps_std", "eps_consensus"}.issubset(df.columns):
            df["analyst_dispersion"] = df["eps_std"].astype(float).abs() / (
                df["eps_consensus"].astype(float).abs() + eps_v
            )
            derived.append("analyst_dispersion")

        if not derived:
            raise ValueError(
                "filings_df does not contain a complete column group for any fundamental ratio."
            )

        self.derived_cols = tuple(derived)
        self._aligner = PointInTimeAligner(
            df,
            value_cols=self.derived_cols,
            release_col=release_col,
            obs_date_col=obs_date_col,
            ticker_col=ticker_col,
            clock=clock or DecisionClock(),
            prefix=prefix,
            emit_age=emit_age,
            emit_revision_delta=emit_revision_delta,
            max_staleness_days=max_staleness_days,
            role=FeatureRole.ALPHA,
            source="sec_edgar_pit",
            frequency="quarterly",
        )
        self.produces = self._aligner.produces

    def transform(self, data: MarketData) -> MarketData:
        return self._aligner.transform(data)


class EventDecayKernelTransformer(BaseFeatureTransformer):
    """Multi-event causal post-event decay & known-future countdown kernel transformer."""

    role = FeatureRole.EVENT
    requires_fit = False
    requires = ()

    def __init__(
        self,
        event_schedules: Mapping[str, pd.DataFrame],
        *,
        ticker_col: str | None = None,
        event_col: str = "event_timestamp",
        known_from_col: str | None = None,
        post_half_life_days: float = 5.0,
        pre_half_life_days: float = 5.0,
        clock: DecisionClock | None = None,
        emit_future: bool = True,
    ) -> None:
        if not event_schedules:
            raise ValueError(
                "event_schedules must contain at least one named schedule."
            )
        self.scope = (
            FeatureScope.ASSET if ticker_col is not None else FeatureScope.MACRO
        )
        self._aligners: list[EventScheduleAligner] = []
        produced: list[str] = []
        for ev_name, ev_df in event_schedules.items():
            aligner = EventScheduleAligner(
                ev_df,
                event_col=event_col,
                ticker_col=ticker_col,
                known_from_col=known_from_col,
                clock=clock,
                prefix=str(ev_name),
                post_half_life_days=post_half_life_days,
                pre_half_life_days=pre_half_life_days,
                emit_future=emit_future,
                source="event_schedule",
                frequency="event",
            )
            self._aligners.append(aligner)
            produced.extend(aligner.produces)
        self.produces = tuple(produced)

    def transform(self, data: MarketData) -> MarketData:
        curr = data
        for aligner in self._aligners:
            curr = aligner.transform(curr)
        return curr


__all__ = ["EventDecayKernelTransformer", "FundamentalQualityValueTransformer"]
