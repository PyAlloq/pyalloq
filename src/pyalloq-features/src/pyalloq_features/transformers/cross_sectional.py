"""Cross-sectional normalization transformers: Rank, Rank-Gauss, and Sector Neutralization."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, cast

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureMeta, FeatureRole, FeatureScope
from scipy.special import ndtri

from pyalloq_features.core.base import BaseFeatureTransformer


class CrossSectionalRank(BaseFeatureTransformer):
    """
    Ranks a feature cross-sectionality across all available assets at timestamp T.
    """

    scope = FeatureScope.ASSET
    role = FeatureRole.ALPHA

    def __init__(self, target_feature: str) -> None:
        self.target_feature = target_feature
        self.out_col = f"{target_feature}_cs_rank"
        self.requires = (target_feature,)
        self.produces = (self.out_col,)

    def transform(self, data: MarketData) -> MarketData:
        df_features = data.features[self.target_feature]
        cs_rank = df_features.rank(axis=1, pct=True)
        return self._attach(data, features={self.out_col: cs_rank})


class RankGaussTransformer(BaseFeatureTransformer):
    """Cross-sectional rank -> inverse normal CDF (Rank-Gauss) normalizer.

    Maps finite assets at each timestamp ``t`` via ``Phi^{-1}(rank / (n_valid + 1))``
    and clips extremes, remaining safe for ragged universes (``NaN`` preserved).
    """

    scope = FeatureScope.ASSET
    role = FeatureRole.ALPHA
    requires_fit = False

    def __init__(
        self,
        target_features: str | Sequence[str],
        *,
        clip: float = 4.0,
        suffix: str = "rank_gauss",
        in_place: bool = False,
    ) -> None:
        self.targets: tuple[str, ...] = (
            (target_features,)
            if isinstance(target_features, str)
            else tuple(target_features)
        )
        if not self.targets:
            raise ValueError(
                "RankGaussTransformer requires at least one target feature."
            )
        self.clip = max(1.0, float(clip))
        self.suffix = suffix
        self.in_place = bool(in_place)
        self.requires = self.targets
        self.produces = (
            self.targets
            if self.in_place
            else tuple(f"{k}_{self.suffix}" for k in self.targets)
        )

    def transform(self, data: MarketData) -> MarketData:
        out_features: dict[str, pd.DataFrame] = {}
        out_meta: dict[str, FeatureMeta] = {}

        for src_key, out_key in zip(self.targets, self.produces, strict=True):
            df = data.features[src_key]
            ranks = df.rank(axis=1, method="average", na_option="keep")
            n_valid = df.notna().sum(axis=1).astype(np.float64)
            u = ranks.div(n_valid + 1.0, axis=0)
            arr_u = u.to_numpy(dtype=np.float64)
            finite_mask = np.isfinite(arr_u)
            gauss_arr = np.full_like(arr_u, np.nan, dtype=np.float64)
            if np.any(finite_mask):
                u_clipped = np.clip(arr_u[finite_mask], 1e-6, 1.0 - 1e-6)
                gauss_arr[finite_mask] = np.clip(
                    cast(np.ndarray, ndtri(u_clipped)), -self.clip, self.clip
                )

            out_df = pd.DataFrame(
                gauss_arr, index=df.index, columns=df.columns, dtype=np.float64
            )
            role = (
                data.feature_metadata[src_key].role
                if src_key in data.feature_metadata
                else self.role
            )
            out_features[out_key] = out_df
            out_meta[out_key] = FeatureMeta(
                name=out_key,
                scope=FeatureScope.ASSET,
                role=role,
                source=self.source,
                frequency=self.frequency,
                is_causal=True,
                requires_fit=False,
                dependencies=(src_key,),
            )

        return self._attach(data, features=out_features, metadata=out_meta)


class SectorNeutralizer(BaseFeatureTransformer):
    """Cross-sectional sector-neutral demeaning, z-scoring, or rank neutralization.

    Resolves sector labels from an explicit ``sector_map`` or
    ``MarketData.cross_sectional[sector_col]``, falling back to market-wide
    neutralization for singleton sectors or when sector metadata is absent.
    """

    scope = FeatureScope.ASSET
    role = FeatureRole.ALPHA
    requires_fit = False

    def __init__(
        self,
        target_features: str | Sequence[str],
        *,
        sector_col: str = "sector",
        sector_map: Mapping[str, str] | None = None,
        method: Literal["demean", "zscore", "rank"] = "zscore",
        suffix: str = "sector_neutral",
        in_place: bool = False,
        eps: float = 1e-8,
    ) -> None:
        self.targets: tuple[str, ...] = (
            (target_features,)
            if isinstance(target_features, str)
            else tuple(target_features)
        )
        if not self.targets:
            raise ValueError("SectorNeutralizer requires at least one target feature.")
        self.sector_col = sector_col
        self.sector_map = dict(sector_map) if sector_map is not None else None
        self.method: Literal["demean", "zscore", "rank"] = method
        self.suffix = suffix
        self.in_place = bool(in_place)
        self.eps = max(1e-12, float(eps))
        self.requires = self.targets
        self.produces = (
            self.targets
            if self.in_place
            else tuple(f"{k}_{self.suffix}" for k in self.targets)
        )

    def _resolve_sectors(self, data: MarketData, columns: Sequence[str]) -> list[str]:
        if self.sector_map is not None:
            return [str(self.sector_map.get(str(c), "__MARKET__")) for c in columns]
        cs = data.cross_sectional
        if cs is not None and self.sector_col in cs.columns:
            if all(str(c) in cs.index for c in columns):
                return [str(cs.loc[str(c), self.sector_col]) for c in columns]
            for id_col in ("ticker", "asset", "symbol"):
                if id_col in cs.columns:
                    mapping = dict(
                        zip(
                            cs[id_col].astype(str),
                            cs[self.sector_col].astype(str),
                            strict=True,
                        )
                    )
                    return [mapping.get(str(c), "__MARKET__") for c in columns]
        return ["__MARKET__" for _ in columns]

    def _neutralize_frame(
        self, df: pd.DataFrame, sector_labels: list[str]
    ) -> pd.DataFrame:
        arr = df.to_numpy(dtype=np.float64)
        out = np.full_like(arr, np.nan, dtype=np.float64)
        t_len, n_assets = arr.shape
        if n_assets == 0 or t_len == 0:
            return pd.DataFrame(
                out, index=df.index, columns=df.columns, dtype=np.float64
            )

        groups: dict[str, list[int]] = {}
        for j, sec in enumerate(sector_labels):
            groups.setdefault(sec, []).append(j)

        for t in range(t_len):
            row = arr[t]
            finite_all = np.isfinite(row)
            if not np.any(finite_all):
                continue
            mkt_vals = row[finite_all]
            mkt_mean = float(np.mean(mkt_vals))
            mkt_std = float(np.std(mkt_vals, ddof=0))

            # Precompute market-wide ranks if needed for fallback
            mkt_ranks: np.ndarray | None = None
            if self.method == "rank":
                mkt_ranks = (
                    pd.Series(row)
                    .rank(pct=True, na_option="keep")
                    .to_numpy(dtype=np.float64)
                    - 0.5
                )

            for idxs in groups.values():
                idx_arr = np.asarray(idxs, dtype=np.int64)
                sub = row[idx_arr]
                sub_fin = np.isfinite(sub)
                n_fin = int(np.sum(sub_fin))
                if n_fin == 0:
                    continue
                if n_fin >= 2:
                    vals = sub[sub_fin]
                    if self.method == "demean":
                        out[t, idx_arr[sub_fin]] = vals - float(np.mean(vals))
                    elif self.method == "zscore":
                        mu = float(np.mean(vals))
                        sd = float(np.std(vals, ddof=0))
                        out[t, idx_arr[sub_fin]] = (vals - mu) / (sd + self.eps)
                    elif self.method == "rank":
                        r_sub = (
                            pd.Series(sub)
                            .rank(pct=True, na_option="keep")
                            .to_numpy(dtype=np.float64)
                            - 0.5
                        )
                        out[t, idx_arr[sub_fin]] = r_sub[sub_fin]
                    else:
                        raise ValueError(f"Unsupported method '{self.method}'.")
                else:
                    # Singleton sector falls back to market-wide neutralization
                    if self.method == "demean":
                        out[t, idx_arr[sub_fin]] = sub[sub_fin] - mkt_mean
                    elif self.method == "zscore":
                        out[t, idx_arr[sub_fin]] = (sub[sub_fin] - mkt_mean) / (
                            mkt_std + self.eps
                        )
                    elif self.method == "rank":
                        assert mkt_ranks is not None
                        out[t, idx_arr[sub_fin]] = mkt_ranks[idx_arr[sub_fin]]

        return pd.DataFrame(out, index=df.index, columns=df.columns, dtype=np.float64)

    def transform(self, data: MarketData) -> MarketData:
        out_features: dict[str, pd.DataFrame] = {}
        out_meta: dict[str, FeatureMeta] = {}

        for src_key, out_key in zip(self.targets, self.produces, strict=True):
            df = data.features[src_key]
            sectors = self._resolve_sectors(data, list(map(str, df.columns)))
            neut_df = self._neutralize_frame(df, sectors)
            role = (
                data.feature_metadata[src_key].role
                if src_key in data.feature_metadata
                else self.role
            )
            out_features[out_key] = neut_df
            out_meta[out_key] = FeatureMeta(
                name=out_key,
                scope=FeatureScope.ASSET,
                role=role,
                source=self.source,
                frequency=self.frequency,
                is_causal=True,
                requires_fit=False,
                dependencies=(src_key,),
            )

        return self._attach(data, features=out_features, metadata=out_meta)


__all__ = ["CrossSectionalRank", "RankGaussTransformer", "SectorNeutralizer"]
