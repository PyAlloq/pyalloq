"""Macro, rates, credit spread, cross-asset, and vintage surprise transformers."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from pyalloq_core.clock import DecisionClock
from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureMeta, FeatureRole, FeatureScope

from pyalloq_features.aligners.pit import PointInTimeAligner
from pyalloq_features.core.base import BaseFeatureTransformer


def _align_macro_table(
    raw_df: pd.DataFrame,
    value_cols: list[str],
    data: MarketData,
    *,
    release_col: str | None,
    obs_date_col: str,
    clock: DecisionClock,
    out_name: str,
    emit_age: bool,
    emit_revision_delta: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
    """Align a macro DataFrame causally onto ``data.prices.index``."""
    if release_col is not None:
        aligner = PointInTimeAligner(
            raw_df,
            value_cols=value_cols,
            release_col=release_col,
            obs_date_col=obs_date_col,
            ticker_col=None,
            clock=clock,
            out_name=out_name,
            emit_age=emit_age,
            emit_revision_delta=emit_revision_delta,
            role=FeatureRole.REGIME,
        )
        aligned_md = aligner.transform(data)
        vals = aligned_md.features[out_name]
        ages = aligned_md.features.get(f"{out_name}_age_days") if emit_age else None
        revs = (
            aligned_md.features.get(f"{out_name}_revision_delta")
            if emit_revision_delta
            else None
        )
        return vals, ages, revs

    df = raw_df.copy()
    if obs_date_col in df.columns and not isinstance(df.index, pd.DatetimeIndex):
        df = df.set_index(pd.to_datetime(df[obs_date_col]))
    df.index = pd.to_datetime(df.index)
    idx = data.prices.index
    if isinstance(idx, pd.DatetimeIndex):
        if idx.tz is not None and df.index.tz is None:
            df.index = df.index.tz_localize(idx.tz)
        elif idx.tz is None and df.index.tz is not None:
            df.index = df.index.tz_convert("UTC").tz_localize(None)
    aligned = df[value_cols].sort_index().reindex(idx).ffill()
    return aligned, None, None


class YieldCurveNelsonSiegelTransformer(BaseFeatureTransformer):
    """Causal Nelson-Siegel Yield Curve Factors (Level, Slope, Curvature) & Spreads."""

    scope = FeatureScope.MACRO
    role = FeatureRole.REGIME
    requires_fit = False
    requires = ()

    def __init__(
        self,
        yields_df: pd.DataFrame,
        maturity_map: Mapping[str, float],
        *,
        decay_lambda: float = 0.7308,
        release_col: str | None = None,
        obs_date_col: str = "observation_date",
        clock: DecisionClock | None = None,
        out_col: str = "yield_curve",
        emit_age: bool = True,
    ) -> None:
        if not maturity_map:
            raise ValueError("maturity_map must map at least 3 tenor columns to years.")
        self.yields_df = yields_df.copy()
        self.maturity_map = {str(k): float(v) for k, v in maturity_map.items()}
        self.decay_lambda = max(1e-4, float(decay_lambda))
        self.release_col = release_col
        self.obs_date_col = obs_date_col
        self.clock = clock or DecisionClock()
        self.out_col = out_col
        self.emit_age = bool(emit_age and release_col is not None)

        missing = set(self.maturity_map.keys()) - set(self.yields_df.columns)
        if missing:
            raise ValueError(f"yields_df missing tenor columns: {sorted(missing)}")

        produced = [self.out_col]
        if self.emit_age:
            produced.append(f"{self.out_col}_age_days")
        self.produces = tuple(produced)

    def transform(self, data: MarketData) -> MarketData:
        tenor_cols = list(self.maturity_map.keys())
        taus = np.array([self.maturity_map[c] for c in tenor_cols], dtype=np.float64)
        aligned_y, age_df, _ = _align_macro_table(
            self.yields_df,
            tenor_cols,
            data,
            release_col=self.release_col,
            obs_date_col=self.obs_date_col,
            clock=self.clock,
            out_name=f"__{self.out_col}_raw",
            emit_age=self.emit_age,
        )

        # Precompute Nelson-Siegel factor loadings (M, 3)
        lam_tau = np.clip(self.decay_lambda * taus, 1e-8, None)
        l1 = (1.0 - np.exp(-lam_tau)) / lam_tau
        l2 = l1 - np.exp(-lam_tau)
        loadings = np.column_stack([np.ones_like(taus), l1, l2])

        idx_10y = int(np.argmin(np.abs(taus - 10.0)))
        idx_2y = int(np.argmin(np.abs(taus - 2.0)))
        idx_3m = int(np.argmin(np.abs(taus - 0.25)))

        y_np = aligned_y.to_numpy(dtype=np.float64)
        t_len = len(aligned_y)
        out_mat = np.full((t_len, 5), np.nan, dtype=np.float64)

        for t in range(t_len):
            row = y_np[t]
            fin = np.isfinite(row)
            if int(np.sum(fin)) >= 3:
                x_sub = loadings[fin]
                y_sub = row[fin]
                beta = np.linalg.lstsq(x_sub, y_sub, rcond=None)[0]
                out_mat[t, 0] = float(beta[0])
                out_mat[t, 1] = float(beta[1])
                out_mat[t, 2] = float(beta[2])
            if np.isfinite(row[idx_10y]) and np.isfinite(row[idx_2y]):
                out_mat[t, 3] = float(row[idx_10y] - row[idx_2y])
            if np.isfinite(row[idx_10y]) and np.isfinite(row[idx_3m]):
                out_mat[t, 4] = float(row[idx_10y] - row[idx_3m])

        idx = data.prices.index
        out_df = pd.DataFrame(
            out_mat,
            index=idx,
            columns=[
                "ns_level",
                "ns_slope",
                "ns_curvature",
                "slope_10y_2y",
                "slope_10y_3m",
            ],
            dtype=np.float64,
        )
        age_key = (
            f"{self.out_col}_age_days" if self.emit_age and age_df is not None else None
        )
        out_features: dict[str, pd.DataFrame] = {self.out_col: out_df}
        out_meta: dict[str, FeatureMeta] = {
            self.out_col: FeatureMeta(
                name=self.out_col,
                scope=FeatureScope.MACRO,
                role=FeatureRole.REGIME,
                source=self.source,
                frequency=self.frequency,
                is_causal=True,
                requires_fit=False,
                staleness_key=age_key,
            )
        }
        if age_key is not None and age_df is not None:
            age_renamed = age_df.copy()
            age_renamed.columns = [age_key]
            out_features[age_key] = age_renamed
            out_meta[age_key] = FeatureMeta(
                name=age_key,
                scope=FeatureScope.MACRO,
                role=FeatureRole.STALENESS,
                source=self.source,
                frequency=self.frequency,
                is_causal=True,
                requires_fit=False,
            )

        return self._attach(data, features=out_features, metadata=out_meta)


class CreditAndCrossAssetTransformer(BaseFeatureTransformer):
    """Credit spreads (HY-IG OAS) and cross-asset regime ratios (Copper/Gold, DXY, Roll Yield)."""

    scope = FeatureScope.MACRO
    role = FeatureRole.REGIME
    requires_fit = False
    requires = ()

    def __init__(
        self,
        macro_df: pd.DataFrame,
        *,
        zscore_window: int = 63,
        release_col: str | None = None,
        obs_date_col: str = "observation_date",
        clock: DecisionClock | None = None,
        out_col: str = "credit_cross_asset",
        emit_age: bool = True,
        eps: float = 1e-8,
    ) -> None:
        self.macro_df = macro_df.copy()
        self.zscore_window = max(5, int(zscore_window))
        self.release_col = release_col
        self.obs_date_col = obs_date_col
        self.clock = clock or DecisionClock()
        self.out_col = out_col
        self.emit_age = bool(emit_age and release_col is not None)
        self.eps = max(1e-12, float(eps))

        meta_skip = {obs_date_col}
        if release_col is not None:
            meta_skip.add(release_col)
        self._value_cols = [c for c in self.macro_df.columns if c not in meta_skip]
        if not self._value_cols:
            raise ValueError("macro_df contains no numeric value columns.")

        produced = [self.out_col]
        if self.emit_age:
            produced.append(f"{self.out_col}_age_days")
        self.produces = tuple(produced)

    def _rolling_z(self, s: pd.Series) -> pd.Series:
        min_p = max(3, self.zscore_window // 3)
        mu = s.rolling(window=self.zscore_window, min_periods=min_p).mean()
        sd = s.rolling(window=self.zscore_window, min_periods=min_p).std()
        return (s - mu) / (sd + self.eps)

    def transform(self, data: MarketData) -> MarketData:
        aligned, age_df, _ = _align_macro_table(
            self.macro_df,
            self._value_cols,
            data,
            release_col=self.release_col,
            obs_date_col=self.obs_date_col,
            clock=self.clock,
            out_name=f"__{self.out_col}_raw",
            emit_age=self.emit_age,
        )
        cols_out: dict[str, pd.Series] = {}

        if "hy_oas" in aligned.columns and "ig_oas" in aligned.columns:
            spread = aligned["hy_oas"] - aligned["ig_oas"]
            cols_out["hy_ig_oas_spread"] = spread
            cols_out["hy_ig_oas_zscore"] = self._rolling_z(spread)
        if "copper" in aligned.columns and "gold" in aligned.columns:
            ratio = aligned["copper"] / aligned["gold"].clip(lower=self.eps)
            cols_out["copper_gold_ratio"] = ratio
            cols_out["copper_gold_zscore"] = self._rolling_z(ratio)
        if "dxy" in aligned.columns:
            cols_out["dxy_trend_zscore"] = self._rolling_z(aligned["dxy"])
        if "front_future" in aligned.columns and "second_future" in aligned.columns:
            roll = (
                aligned["front_future"] / aligned["second_future"].clip(lower=self.eps)
                - 1.0
            )
            cols_out["commodity_roll_yield"] = roll

        if not cols_out:
            for c in self._value_cols:
                cols_out[c] = aligned[c]
                cols_out[f"{c}_zscore"] = self._rolling_z(aligned[c])

        out_df = pd.DataFrame(cols_out, index=data.prices.index, dtype=np.float64)
        age_key = (
            f"{self.out_col}_age_days" if self.emit_age and age_df is not None else None
        )
        out_features: dict[str, pd.DataFrame] = {self.out_col: out_df}
        out_meta: dict[str, FeatureMeta] = {
            self.out_col: FeatureMeta(
                name=self.out_col,
                scope=FeatureScope.MACRO,
                role=FeatureRole.REGIME,
                source=self.source,
                frequency=self.frequency,
                is_causal=True,
                requires_fit=False,
                staleness_key=age_key,
            )
        }
        if age_key is not None and age_df is not None:
            age_renamed = age_df.copy()
            age_renamed.columns = [age_key]
            out_features[age_key] = age_renamed
            out_meta[age_key] = FeatureMeta(
                name=age_key,
                scope=FeatureScope.MACRO,
                role=FeatureRole.STALENESS,
                source=self.source,
                frequency=self.frequency,
                is_causal=True,
                requires_fit=False,
            )

        return self._attach(data, features=out_features, metadata=out_meta)


class MacroSurpriseTransformer(BaseFeatureTransformer):
    """ALFRED-style vintage-dated Macro Surprise Index with revision deltas & staleness."""

    scope = FeatureScope.MACRO
    role = FeatureRole.REGIME
    requires_fit = False
    requires = ()

    def __init__(
        self,
        surprises_df: pd.DataFrame,
        *,
        actual_col: str = "actual",
        consensus_col: str = "consensus",
        release_col: str = "release_timestamp",
        obs_date_col: str = "observation_date",
        clock: DecisionClock | None = None,
        norm_window: int = 24,
        out_col: str = "macro_surprise",
        emit_age: bool = True,
        emit_revision_delta: bool = True,
        eps: float = 1e-6,
    ) -> None:
        required = {actual_col, consensus_col, release_col, obs_date_col}
        missing = required - set(surprises_df.columns)
        if missing:
            raise ValueError(
                f"surprises_df is missing required columns: {sorted(missing)}"
            )
        self.surprises_df = surprises_df.copy()
        self.surprises_df["_raw_surprise"] = self.surprises_df[actual_col].astype(
            float
        ) - self.surprises_df[consensus_col].astype(float)
        self.actual_col = actual_col
        self.release_col = release_col
        self.obs_date_col = obs_date_col
        self.clock = clock or DecisionClock()
        self.norm_window = max(4, int(norm_window))
        self.out_col = out_col
        self.emit_age = bool(emit_age)
        self.emit_revision_delta = bool(emit_revision_delta)
        self.eps = max(1e-12, float(eps))

        produced = [self.out_col]
        if self.emit_age:
            produced.append(f"{self.out_col}_age_days")
        if self.emit_revision_delta:
            produced.append(f"{self.out_col}_revision_delta")
        self.produces = tuple(produced)

    def transform(self, data: MarketData) -> MarketData:
        vals, age_df, rev_df = _align_macro_table(
            self.surprises_df,
            ["_raw_surprise", self.actual_col],
            data,
            release_col=self.release_col,
            obs_date_col=self.obs_date_col,
            clock=self.clock,
            out_name=self.out_col,
            emit_age=self.emit_age,
            emit_revision_delta=self.emit_revision_delta,
        )
        raw_surp = vals["_raw_surprise"]
        roll_sd = (
            raw_surp.rolling(window=self.norm_window, min_periods=2)
            .std()
            .fillna(raw_surp.expanding(min_periods=1).std().fillna(1.0))
        )
        surp_z = raw_surp / (roll_sd + self.eps)

        out_df = pd.DataFrame(
            {
                "surprise": raw_surp,
                "surprise_zscore": surp_z,
                "actual": vals[self.actual_col],
            },
            index=data.prices.index,
            dtype=np.float64,
        )
        age_key = (
            f"{self.out_col}_age_days" if self.emit_age and age_df is not None else None
        )
        out_features: dict[str, pd.DataFrame] = {self.out_col: out_df}
        out_meta: dict[str, FeatureMeta] = {
            self.out_col: FeatureMeta(
                name=self.out_col,
                scope=FeatureScope.MACRO,
                role=FeatureRole.REGIME,
                source=self.source,
                frequency=self.frequency,
                is_causal=True,
                requires_fit=False,
                staleness_key=age_key,
            )
        }
        if age_key is not None and age_df is not None:
            out_features[age_key] = age_df
            out_meta[age_key] = FeatureMeta(
                name=age_key,
                scope=FeatureScope.MACRO,
                role=FeatureRole.STALENESS,
                source=self.source,
                frequency=self.frequency,
                is_causal=True,
                requires_fit=False,
            )
        if self.emit_revision_delta and rev_df is not None:
            rev_key = f"{self.out_col}_revision_delta"
            out_features[rev_key] = rev_df
            out_meta[rev_key] = FeatureMeta(
                name=rev_key,
                scope=FeatureScope.MACRO,
                role=FeatureRole.REGIME,
                source=self.source,
                frequency=self.frequency,
                is_causal=True,
                requires_fit=False,
                staleness_key=age_key,
            )

        return self._attach(data, features=out_features, metadata=out_meta)


__all__ = [
    "CreditAndCrossAssetTransformer",
    "MacroSurpriseTransformer",
    "YieldCurveNelsonSiegelTransformer",
]
