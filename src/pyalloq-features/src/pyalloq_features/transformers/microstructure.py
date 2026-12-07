"""Liquidity, market-impact, realized semivariance, and range-volatility transformers."""

from __future__ import annotations

import math
from typing import cast

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureRole, FeatureScope
from scipy.special import ndtr

from pyalloq_features.core.base import BaseFeatureTransformer
from pyalloq_features.core.context import ComputeContext


class LiquidityMicrostructureTransformer(BaseFeatureTransformer):
    """Causal execution-liquidity and informed-trading proxies for TCA, RL, and MPC.

    Emits any enabled subset of:
    - ``liquidity_amihud``: rolling log-stabilized Amihud illiquidity ``|r_t| / (P_t * V_t)``
    - ``spread_roll``: Roll (1984) effective bid-ask spread from lag-1 return covariance
    - ``spread_corwin_schultz``: Corwin-Schultz (2012) high-low effective spread
    - ``vpin_proxy``: VPIN via signed volume (when supplied) or Bulk-Volume Classification
    """

    scope = FeatureScope.ASSET
    role = FeatureRole.LIQUIDITY
    requires_fit = False

    def __init__(
        self,
        window: int = 20,
        *,
        volume_key: str = "volume",
        high_key: str = "high",
        low_key: str = "low",
        buy_volume_key: str | None = None,
        sell_volume_key: str | None = None,
        include_amihud: bool = True,
        include_roll: bool = True,
        include_corwin_schultz: bool = True,
        include_vpin: bool = True,
        eps: float = 1e-12,
    ) -> None:
        self.window = max(2, int(window))
        self.volume_key = volume_key
        self.high_key = high_key
        self.low_key = low_key
        self.buy_volume_key = buy_volume_key
        self.sell_volume_key = sell_volume_key
        self.include_amihud = bool(include_amihud)
        self.include_roll = bool(include_roll)
        self.include_corwin_schultz = bool(include_corwin_schultz)
        self.include_vpin = bool(include_vpin)
        self.eps = float(max(1e-15, eps))

        produced: list[str] = []
        if self.include_amihud:
            produced.append("liquidity_amihud")
        if self.include_roll:
            produced.append("spread_roll")
        if self.include_corwin_schultz:
            produced.append("spread_corwin_schultz")
        if self.include_vpin:
            produced.append("vpin_proxy")
        self.requires = ()
        self.produces = tuple(produced)

    def transform(self, data: MarketData) -> MarketData:
        return self.transform_with_context(data, None)

    def transform_with_context(
        self,
        data: MarketData,
        context: ComputeContext | None = None,
    ) -> MarketData:
        prices = data.prices
        idx = prices.index
        assets = list(prices.columns)
        rets = (
            context.simple_returns(data)
            if context is not None
            else prices.pct_change(fill_method=None)
        )
        min_p = max(2, self.window // 3)
        out: dict[str, pd.DataFrame] = {}

        has_vol = self.volume_key in data.features
        vol_df = (
            data.features[self.volume_key].reindex(index=idx, columns=assets)
            if has_vol
            else None
        )

        if self.include_amihud:
            if vol_df is not None:
                dollar_vol = (prices * vol_df).clip(lower=self.eps)
                illiq = cast(pd.DataFrame, np.log1p(rets.abs() / dollar_vol))
                out["liquidity_amihud"] = illiq.rolling(
                    window=self.window, min_periods=min_p
                ).mean()
            else:
                out["liquidity_amihud"] = pd.DataFrame(
                    np.nan, index=idx, columns=assets, dtype=np.float64
                )

        if self.include_roll:
            rets_lag = rets.shift(1)
            cov_1 = rets.rolling(window=self.window, min_periods=min_p).cov(rets_lag)
            roll_spread = cast(pd.DataFrame, 2.0 * np.sqrt((-cov_1).clip(lower=0.0)))
            out["spread_roll"] = roll_spread.astype(np.float64)

        if self.include_corwin_schultz:
            if self.high_key in data.features and self.low_key in data.features:
                high = (
                    data.features[self.high_key]
                    .reindex(index=idx, columns=assets)
                    .clip(lower=self.eps)
                )
                low = (
                    data.features[self.low_key]
                    .reindex(index=idx, columns=assets)
                    .clip(lower=self.eps)
                )
                # Ensure high >= low safely
                high = high.where(high >= low, low)
                log_hl_sq = cast(pd.DataFrame, np.log(high / low)) ** 2
                beta = log_hl_sq + log_hl_sq.shift(1)

                high_prev = high.shift(1)
                low_prev = low.shift(1)
                high_2 = high.where(high >= high_prev, high_prev)
                low_2 = low.where(low <= low_prev, low_prev)
                gamma_cs = cast(pd.DataFrame, np.log(high_2 / low_2)) ** 2

                k_cs = 3.0 - 2.0 * math.sqrt(2.0)
                alpha_cs = cast(
                    pd.DataFrame,
                    (np.sqrt(2.0 * beta) - np.sqrt(beta)) / k_cs
                    - np.sqrt(gamma_cs / k_cs),
                ).clip(lower=0.0)
                exp_a = cast(pd.DataFrame, np.exp(alpha_cs.clip(0.0, 20.0)))
                cs_daily = (2.0 * (exp_a - 1.0)) / (1.0 + exp_a)
                out["spread_corwin_schultz"] = cs_daily.rolling(
                    window=self.window, min_periods=min_p
                ).mean()
            else:
                out["spread_corwin_schultz"] = pd.DataFrame(
                    np.nan, index=idx, columns=assets, dtype=np.float64
                )

        if self.include_vpin:
            if (
                self.buy_volume_key is not None
                and self.sell_volume_key is not None
                and self.buy_volume_key in data.features
                and self.sell_volume_key in data.features
            ):
                v_buy = (
                    data.features[self.buy_volume_key]
                    .reindex(index=idx, columns=assets)
                    .clip(lower=0.0)
                )
                v_sell = (
                    data.features[self.sell_volume_key]
                    .reindex(index=idx, columns=assets)
                    .clip(lower=0.0)
                )
                v_tot = (v_buy + v_sell).clip(lower=self.eps)
                imbal = (v_buy - v_sell).abs()
                vpin = imbal.rolling(window=self.window, min_periods=min_p).sum() / (
                    v_tot.rolling(window=self.window, min_periods=min_p).sum()
                    + self.eps
                )
                out["vpin_proxy"] = vpin.clip(0.0, 1.0)
            elif vol_df is not None:
                v_pos = vol_df.clip(lower=0.0)
                sigma = (
                    rets.rolling(window=self.window, min_periods=min_p)
                    .std()
                    .clip(lower=1e-6)
                )
                z_score = (rets / sigma).fillna(0.0)
                buy_prob = pd.DataFrame(
                    ndtr(z_score.to_numpy(dtype=np.float64)),
                    index=idx,
                    columns=assets,
                )
                v_buy = v_pos * buy_prob
                v_sell = v_pos - v_buy
                imbal = (v_buy - v_sell).abs()
                vpin = imbal.rolling(window=self.window, min_periods=min_p).sum() / (
                    v_pos.rolling(window=self.window, min_periods=min_p).sum()
                    + self.eps
                )
                out["vpin_proxy"] = vpin.clip(0.0, 1.0)
            else:
                out["vpin_proxy"] = pd.DataFrame(
                    np.nan, index=idx, columns=assets, dtype=np.float64
                )

        return self._attach(data, features=out)


class RealizedVolatilityAndSemivarianceTransformer(BaseFeatureTransformer):
    """Causal upside/downside realized semivariance and OHLC range volatility estimators."""

    scope = FeatureScope.ASSET
    role = FeatureRole.RISK
    requires_fit = False

    def __init__(
        self,
        window: int = 21,
        *,
        annualization_factor: float = 252.0,
        open_key: str = "open",
        high_key: str = "high",
        low_key: str = "low",
        include_range_vols: bool = True,
    ) -> None:
        self.window = max(2, int(window))
        self.annualization_factor = float(annualization_factor)
        self.open_key = open_key
        self.high_key = high_key
        self.low_key = low_key
        self.include_range_vols = bool(include_range_vols)

        base_cols = (
            "realized_semivol_up",
            "realized_semivol_down",
            "semivar_asymmetry",
        )
        self.requires = ()
        self.produces = (
            (*base_cols, "vol_garman_klass", "vol_yang_zhang")
            if self.include_range_vols
            else base_cols
        )

    def transform(self, data: MarketData) -> MarketData:
        return self.transform_with_context(data, None)

    def transform_with_context(
        self,
        data: MarketData,
        context: ComputeContext | None = None,
    ) -> MarketData:
        prices = data.prices
        idx = prices.index
        assets = list(prices.columns)
        rets = (
            context.simple_returns(data)
            if context is not None
            else prices.pct_change(fill_method=None)
        )
        min_p = max(2, self.window // 3)
        ann = self.annualization_factor

        pos_sq = rets.clip(lower=0.0) ** 2
        neg_sq = rets.clip(upper=0.0) ** 2

        semivar_up = pos_sq.rolling(window=self.window, min_periods=min_p).mean() * ann
        semivar_dn = neg_sq.rolling(window=self.window, min_periods=min_p).mean() * ann

        semivol_up = cast(pd.DataFrame, np.sqrt(semivar_up.clip(lower=0.0)))
        semivol_dn = cast(pd.DataFrame, np.sqrt(semivar_dn.clip(lower=0.0)))
        asym = (semivar_up - semivar_dn) / (semivar_up + semivar_dn + 1e-12)

        out: dict[str, pd.DataFrame] = {
            "realized_semivol_up": semivol_up,
            "realized_semivol_down": semivol_dn,
            "semivar_asymmetry": asym.clip(-1.0, 1.0),
        }

        if self.include_range_vols:
            has_hl = self.high_key in data.features and self.low_key in data.features
            has_o = self.open_key in data.features
            close_rv = (
                rets.rolling(window=self.window, min_periods=min_p).std()
                * math.sqrt(ann)
            ).clip(lower=1e-6)

            if has_hl and has_o:
                open_p = (
                    data.features[self.open_key]
                    .reindex(index=idx, columns=assets)
                    .clip(lower=1e-8)
                )
                high_p = (
                    data.features[self.high_key]
                    .reindex(index=idx, columns=assets)
                    .clip(lower=1e-8)
                )
                low_p = (
                    data.features[self.low_key]
                    .reindex(index=idx, columns=assets)
                    .clip(lower=1e-8)
                )
                close_p = prices.clip(lower=1e-8)
                high_p = pd.DataFrame(
                    np.maximum(high_p, np.maximum(low_p, np.maximum(open_p, close_p))),
                    index=idx,
                    columns=assets,
                )
                low_p = pd.DataFrame(
                    np.minimum(low_p, np.minimum(open_p, close_p)),
                    index=idx,
                    columns=assets,
                )

                log_hl = cast(pd.DataFrame, np.log(high_p / low_p))
                log_co = cast(pd.DataFrame, np.log(close_p / open_p))
                gk_daily = (
                    0.5 * (log_hl**2) - (2.0 * math.log(2.0) - 1.0) * (log_co**2)
                ).clip(lower=0.0)
                gk_vol = cast(
                    pd.DataFrame,
                    np.sqrt(
                        gk_daily.rolling(window=self.window, min_periods=min_p).mean()
                        * ann
                    ),
                )
                out["vol_garman_klass"] = gk_vol.combine_first(close_rv)

                log_oc_prev = cast(pd.DataFrame, np.log(open_p / close_p.shift(1)))
                rs_daily = (
                    cast(pd.DataFrame, np.log(high_p / close_p))
                    * cast(pd.DataFrame, np.log(high_p / open_p))
                    + cast(pd.DataFrame, np.log(low_p / close_p))
                    * cast(pd.DataFrame, np.log(low_p / open_p))
                ).clip(lower=0.0)
                sigma_o2 = log_oc_prev.rolling(
                    window=self.window, min_periods=min_p
                ).var()
                sigma_c2 = log_co.rolling(window=self.window, min_periods=min_p).var()
                sigma_rs2 = rs_daily.rolling(
                    window=self.window, min_periods=min_p
                ).mean()
                k_yz = 0.34 / (1.34 + (self.window + 1.0) / max(1.0, self.window - 1.0))
                yz_var = (sigma_o2 + k_yz * sigma_c2 + (1.0 - k_yz) * sigma_rs2).clip(
                    lower=0.0
                )
                yz_vol = cast(pd.DataFrame, np.sqrt(yz_var * ann))
                out["vol_yang_zhang"] = yz_vol.combine_first(out["vol_garman_klass"])
            elif has_hl:
                high_p = (
                    data.features[self.high_key]
                    .reindex(index=idx, columns=assets)
                    .clip(lower=1e-8)
                )
                low_p = (
                    data.features[self.low_key]
                    .reindex(index=idx, columns=assets)
                    .clip(lower=1e-8)
                )
                high_p = high_p.where(high_p >= low_p, low_p)
                park_daily = (cast(pd.DataFrame, np.log(high_p / low_p)) ** 2) / (
                    4.0 * math.log(2.0)
                )
                park_vol = cast(
                    pd.DataFrame,
                    np.sqrt(
                        park_daily.rolling(window=self.window, min_periods=min_p).mean()
                        * ann
                    ),
                )
                fallback = park_vol.combine_first(close_rv)
                out["vol_garman_klass"] = fallback
                out["vol_yang_zhang"] = fallback
            else:
                out["vol_garman_klass"] = close_rv
                out["vol_yang_zhang"] = close_rv

        return self._attach(data, features=out)


__all__ = [
    "LiquidityMicrostructureTransformer",
    "RealizedVolatilityAndSemivarianceTransformer",
]
