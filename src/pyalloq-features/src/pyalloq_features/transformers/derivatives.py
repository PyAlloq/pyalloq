"""Derivatives and forward-looking option-implied transformers: VRP, Surface, and GEX."""

from __future__ import annotations

import math
from typing import Any, cast

import numpy as np
import pandas as pd
from pyalloq_core.clock import DecisionClock
from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureRole, FeatureScope

from pyalloq_features.core.base import BaseFeatureTransformer
from pyalloq_features.core.context import ComputeContext


class VarianceRiskPremiumTransformer(BaseFeatureTransformer):
    """Causal Variance Risk Premium (IV^2 - RV^2) and Vol-Surface Level/Slope/Curvature."""

    scope = FeatureScope.ASSET
    role = FeatureRole.ALPHA
    requires_fit = False

    def __init__(
        self,
        rv_window: int = 21,
        *,
        implied_vol_key: str = "implied_vol",
        realized_vol_key: str | None = None,
        surface_df: pd.DataFrame | None = None,
        clock: DecisionClock | None = None,
        annualization_factor: float = 252.0,
        eps: float = 1e-8,
    ) -> None:
        self.rv_window = max(2, int(rv_window))
        self.implied_vol_key = implied_vol_key
        self.realized_vol_key = realized_vol_key
        self.surface_df = surface_df.copy() if surface_df is not None else None
        self.clock = clock or DecisionClock()
        self.annualization_factor = float(annualization_factor)
        self.eps = max(1e-12, float(eps))

        self.requires = (self.implied_vol_key,)
        produced = ["vrp", "iv_rv_ratio"]
        if self.surface_df is not None:
            produced.extend(
                ["vol_surface_level", "vol_surface_slope", "vol_surface_curvature"]
            )
        self.produces = tuple(produced)

    def transform(self, data: MarketData) -> MarketData:
        return self.transform_with_context(data, None)

    def transform_with_context(
        self,
        data: MarketData,
        context: ComputeContext | None = None,
    ) -> MarketData:
        idx = data.prices.index
        assets = list(data.prices.columns)
        iv_df = data.features[self.implied_vol_key].reindex(index=idx, columns=assets)

        if self.realized_vol_key is not None and self.realized_vol_key in data.features:
            rv_df = data.features[self.realized_vol_key].reindex(
                index=idx, columns=assets
            )
        elif context is not None:
            rv_df = context.rolling_vol(
                data, window=self.rv_window, annualize=self.annualization_factor
            ).reindex(index=idx, columns=assets)
        else:
            rets = data.prices.pct_change(fill_method=None)
            rv_df = (
                rets.rolling(
                    window=self.rv_window, min_periods=max(2, self.rv_window // 3)
                ).std()
                * math.sqrt(self.annualization_factor)
            ).reindex(index=idx, columns=assets)

        out: dict[str, pd.DataFrame] = {
            "vrp": (iv_df**2) - (rv_df**2),
            "iv_rv_ratio": (iv_df / (rv_df + self.eps)) - 1.0,
        }

        if self.surface_df is not None:
            lvl_mat = np.full((len(idx), len(assets)), np.nan, dtype=np.float64)
            slp_mat = np.full((len(idx), len(assets)), np.nan, dtype=np.float64)
            curv_mat = np.full((len(idx), len(assets)), np.nan, dtype=np.float64)

            if not self.surface_df.empty:
                sdf = self.surface_df.copy()
                if "tau_years" not in sdf.columns:
                    if "expiration" not in sdf.columns:
                        raise ValueError(
                            "surface_df requires either 'tau_years' or 'expiration'."
                        )
                    sdf["tau_years"] = (
                        pd.to_datetime(sdf["expiration"]) - pd.to_datetime(sdf["date"])
                    ).dt.total_seconds() / (365.25 * 86400.0)

                if "quote_timestamp" in sdf.columns:
                    lag = self.clock.availability_lag
                    keep_mask: list[bool] = []
                    for d_raw, q_raw in zip(
                        sdf["date"], sdf["quote_timestamp"], strict=True
                    ):
                        dec_utc = self.clock.resolve_decision_time(d_raw)
                        q_utc = self.clock.normalize_timestamp(q_raw) + lag
                        keep_mask.append(q_utc <= dec_utc)
                    sdf = sdf[keep_mask]

                sdf = sdf[sdf["tau_years"] > 0.0]
                date_map = {pd.Timestamp(d).normalize(): i for i, d in enumerate(idx)}
                asset_map = {str(a): j for j, a in enumerate(assets)}

                for (dt_raw, tkr), grp in sdf.groupby(["date", "ticker"]):
                    r_idx = date_map.get(pd.Timestamp(cast(Any, dt_raw)).normalize())
                    c_idx = asset_map.get(str(tkr))
                    if r_idx is None or c_idx is None:
                        continue
                    tenor_s = grp.groupby("tau_years")["iv"].mean().sort_index()
                    ivs = tenor_s.to_numpy(dtype=np.float64)
                    if len(ivs) == 0:
                        continue
                    lvl_mat[r_idx, c_idx] = float(np.mean(ivs))
                    if len(ivs) >= 2:
                        slp_mat[r_idx, c_idx] = float(ivs[-1] - ivs[0])
                    else:
                        slp_mat[r_idx, c_idx] = 0.0
                    if len(ivs) >= 3:
                        mid = float(ivs[len(ivs) // 2])
                        curv_mat[r_idx, c_idx] = mid - 0.5 * float(ivs[0] + ivs[-1])
                    else:
                        curv_mat[r_idx, c_idx] = 0.0

            out["vol_surface_level"] = pd.DataFrame(
                lvl_mat, index=idx, columns=assets, dtype=np.float64
            ).ffill()
            out["vol_surface_slope"] = pd.DataFrame(
                slp_mat, index=idx, columns=assets, dtype=np.float64
            ).ffill()
            out["vol_surface_curvature"] = pd.DataFrame(
                curv_mat, index=idx, columns=assets, dtype=np.float64
            ).ffill()

        return self._attach(data, features=out)


class DealerGEXAndOITransformer(BaseFeatureTransformer):
    """Point-in-Time Dealer Gamma Exposure (GEX) and Put/Call OI & Volume Ratios."""

    scope = FeatureScope.ASSET
    role = FeatureRole.RISK
    requires_fit = False
    requires = ()

    def __init__(
        self,
        option_chain_df: pd.DataFrame,
        *,
        clock: DecisionClock | None = None,
        contract_multiplier: float = 100.0,
        fallback_iv: float = 0.25,
        ffill_limit: int | None = None,
        eps: float = 1e-8,
    ) -> None:
        required = {
            "date",
            "ticker",
            "strike",
            "expiration",
            "option_type",
            "open_interest",
        }
        missing = required - set(option_chain_df.columns)
        if missing:
            raise ValueError(
                f"option_chain_df is missing required columns: {sorted(missing)}"
            )
        self.option_chain_df = option_chain_df.copy()
        self.clock = clock or DecisionClock()
        self.contract_multiplier = float(contract_multiplier)
        self.fallback_iv = max(1e-4, float(fallback_iv))
        self.ffill_limit = int(ffill_limit) if ffill_limit is not None else None
        self.eps = max(1e-12, float(eps))
        self.produces = ("dealer_gex", "put_call_oi_ratio", "put_call_vol_ratio")

    @staticmethod
    def _bs_gamma(
        spot: float,
        strike: np.ndarray,
        tau: np.ndarray,
        rf: float,
        iv: np.ndarray,
    ) -> np.ndarray:
        sqrt_tau = np.sqrt(np.clip(tau, 1e-6, None))
        iv_safe = np.clip(iv, 1e-4, 5.0)
        denom = iv_safe * sqrt_tau
        d1 = (
            np.log(np.clip(spot / np.clip(strike, 1e-8, None), 1e-8, None))
            + (rf + 0.5 * iv_safe**2) * tau
        ) / denom
        phi_d1 = np.exp(-0.5 * d1**2) / math.sqrt(2.0 * math.pi)
        return phi_d1 / (spot * denom)

    def transform(self, data: MarketData) -> MarketData:
        idx = data.prices.index
        assets = list(data.prices.columns)
        t_len, n_assets = len(idx), len(assets)

        gex_mat = np.full((t_len, n_assets), np.nan, dtype=np.float64)
        pcoi_mat = np.full((t_len, n_assets), np.nan, dtype=np.float64)
        pcvol_mat = np.full((t_len, n_assets), np.nan, dtype=np.float64)

        df = self.option_chain_df.copy()
        if not df.empty:
            if "quote_timestamp" in df.columns:
                lag = self.clock.availability_lag
                keep_mask: list[bool] = []
                for d_raw, q_raw in zip(df["date"], df["quote_timestamp"], strict=True):
                    dec_utc = self.clock.resolve_decision_time(d_raw)
                    q_utc = self.clock.normalize_timestamp(q_raw) + lag
                    keep_mask.append(q_utc <= dec_utc)
                df = df[keep_mask].copy()

            df["tau_years"] = (
                pd.to_datetime(df["expiration"]) - pd.to_datetime(df["date"])
            ).dt.total_seconds() / (365.25 * 86400.0)
            df = df[df["tau_years"] > 1.0 / 365.0]

            date_map = {pd.Timestamp(d).normalize(): i for i, d in enumerate(idx)}
            asset_map = {str(a): j for j, a in enumerate(assets)}
            prices_np = data.prices.to_numpy(dtype=np.float64)
            has_vol = "volume" in df.columns

            for (dt_raw, tkr), grp in df.groupby(["date", "ticker"]):
                r_idx = date_map.get(pd.Timestamp(cast(Any, dt_raw)).normalize())
                c_idx = asset_map.get(str(tkr))
                if r_idx is None or c_idx is None:
                    continue
                spot = float(prices_np[r_idx, c_idx])
                if not np.isfinite(spot) or spot <= 0.0:
                    continue

                rf = (
                    float(data.risk_free_rate.iloc[r_idx])
                    if isinstance(data.risk_free_rate, pd.Series)
                    else float(data.risk_free_rate)
                )
                opt_t = grp["option_type"].astype(str).str.lower().str[0].to_numpy()
                is_call = opt_t == "c"
                is_put = opt_t == "p"
                oi = grp["open_interest"].fillna(0.0).to_numpy(dtype=np.float64)

                if "gamma" in grp.columns and grp["gamma"].notna().all():
                    gamma = grp["gamma"].to_numpy(dtype=np.float64)
                else:
                    strikes = grp["strike"].to_numpy(dtype=np.float64)
                    taus = grp["tau_years"].to_numpy(dtype=np.float64)
                    if "iv" in grp.columns:
                        ivs = (
                            grp["iv"]
                            .fillna(self.fallback_iv)
                            .to_numpy(dtype=np.float64)
                        )
                    else:
                        ivs = np.full(len(grp), self.fallback_iv, dtype=np.float64)
                    gamma = self._bs_gamma(spot, strikes, taus, rf, ivs)
                    if "gamma" in grp.columns:
                        raw_g = grp["gamma"].to_numpy(dtype=np.float64)
                        gamma = np.where(np.isfinite(raw_g), raw_g, gamma)

                signs = np.where(is_call, 1.0, np.where(is_put, -1.0, 0.0))
                gex_val = float(
                    np.sum(
                        signs * gamma * oi * (spot**2) * 0.01 * self.contract_multiplier
                    )
                )
                gex_mat[r_idx, c_idx] = gex_val

                call_oi = float(np.sum(oi[is_call]))
                put_oi = float(np.sum(oi[is_put]))
                pcoi_mat[r_idx, c_idx] = put_oi / (call_oi + self.eps)

                if has_vol:
                    vols = grp["volume"].fillna(0.0).to_numpy(dtype=np.float64)
                    call_v = float(np.sum(vols[is_call]))
                    put_v = float(np.sum(vols[is_put]))
                    pcvol_mat[r_idx, c_idx] = put_v / (call_v + self.eps)

        gex_df = pd.DataFrame(gex_mat, index=idx, columns=assets, dtype=np.float64)
        pcoi_df = pd.DataFrame(pcoi_mat, index=idx, columns=assets, dtype=np.float64)
        pcvol_df = pd.DataFrame(pcvol_mat, index=idx, columns=assets, dtype=np.float64)
        if self.ffill_limit is not None:
            gex_df = gex_df.ffill(limit=self.ffill_limit)
            pcoi_df = pcoi_df.ffill(limit=self.ffill_limit)
            pcvol_df = pcvol_df.ffill(limit=self.ffill_limit)

        return self._attach(
            data,
            features={
                "dealer_gex": gex_df,
                "put_call_oi_ratio": pcoi_df,
                "put_call_vol_ratio": pcvol_df,
            },
        )


__all__ = ["DealerGEXAndOITransformer", "VarianceRiskPremiumTransformer"]
