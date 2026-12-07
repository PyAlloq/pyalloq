"""Declarative cross-feature and regime-conditioned interaction transformers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureMeta, FeatureRole, FeatureScope

from pyalloq_features.core.base import BaseFeatureTransformer


@dataclass(frozen=True, slots=True)
class InteractionSpec:
    """Declarative specification for a causal interaction between two features."""

    left: str
    right: str
    op: Literal["mul", "div", "inv_mul", "diff", "regime_gate"]
    name: str
    left_col: str | None = None
    right_col: str | None = None
    eps: float = 1e-6
    role: FeatureRole = FeatureRole.ALPHA


def _extract_column_or_frame(
    data: MarketData,
    key: str,
    col_name: str | None,
    assets: list[str],
    index: pd.Index,
) -> tuple[pd.DataFrame, FeatureScope]:
    df = data.features[key].reindex(index=index)
    scope = data.infer_feature_scope(key)
    if scope == FeatureScope.ASSET:
        return df.reindex(columns=assets), FeatureScope.ASSET
    if col_name is not None:
        if col_name not in df.columns:
            raise KeyError(f"Column '{col_name}' not found in feature '{key}'.")
        return df[[col_name]], FeatureScope.MACRO
    return df, FeatureScope.MACRO


def _broadcast_to_assets(
    macro_df: pd.DataFrame,
    assets: list[str],
    index: pd.Index,
) -> pd.DataFrame:
    if macro_df.shape[1] == 0:
        return pd.DataFrame(0.0, index=index, columns=assets, dtype=np.float64)
    col_vals = macro_df.iloc[:, 0].to_numpy(dtype=np.float64)[:, None]
    mat = np.repeat(col_vals, len(assets), axis=1)
    return pd.DataFrame(mat, index=index, columns=assets, dtype=np.float64)


class InteractionTransformer(BaseFeatureTransformer):
    """Generates explicit non-linear & regime-conditioned interaction features."""

    scope = FeatureScope.ASSET
    role = FeatureRole.ALPHA
    requires_fit = False

    def __init__(self, specs: Sequence[InteractionSpec]) -> None:
        self.specs = tuple(specs)
        if not self.specs:
            raise ValueError(
                "InteractionTransformer requires at least one InteractionSpec."
            )
        reqs: list[str] = []
        for s in self.specs:
            reqs.append(s.left)
            reqs.append(s.right)
        self.requires = tuple(dict.fromkeys(reqs))
        self.produces = tuple(s.name for s in self.specs)

    def transform(self, data: MarketData) -> MarketData:
        idx = data.prices.index
        assets = list(data.prices.columns)
        out_features: dict[str, pd.DataFrame] = {}
        out_meta: dict[str, FeatureMeta] = {}

        for spec in self.specs:
            left_df, left_scope = _extract_column_or_frame(
                data, spec.left, spec.left_col, assets, idx
            )
            right_df, right_scope = _extract_column_or_frame(
                data, spec.right, spec.right_col, assets, idx
            )

            if left_scope == FeatureScope.ASSET or right_scope == FeatureScope.ASSET:
                out_scope = FeatureScope.ASSET
                l_mat = (
                    left_df
                    if left_scope == FeatureScope.ASSET
                    else _broadcast_to_assets(left_df, assets, idx)
                )
                r_mat = (
                    right_df
                    if right_scope == FeatureScope.ASSET
                    else _broadcast_to_assets(right_df, assets, idx)
                )
                out_cols = assets
            else:
                out_scope = FeatureScope.MACRO
                n_cols = max(1, min(left_df.shape[1], right_df.shape[1]))
                l_mat = left_df.iloc[:, :n_cols].copy()
                r_mat = right_df.iloc[:, :n_cols].copy()
                l_mat.columns = [
                    f"{spec.name}_{i}" if n_cols > 1 else spec.name
                    for i in range(n_cols)
                ]
                r_mat.columns = l_mat.columns
                out_cols = list(l_mat.columns)

            l_np = l_mat.to_numpy(dtype=np.float64)
            r_np = r_mat.to_numpy(dtype=np.float64)
            eps = max(1e-12, float(spec.eps))

            if spec.op == "mul":
                res_np = l_np * r_np
            elif spec.op == "div":
                denom = np.where(
                    np.abs(r_np) > eps, r_np, np.where(r_np >= 0.0, eps, -eps)
                )
                res_np = l_np / denom
            elif spec.op == "inv_mul":
                res_np = l_np / (np.abs(r_np) + eps)
            elif spec.op == "diff":
                res_np = l_np - r_np
            elif spec.op == "regime_gate":
                res_np = l_np * np.clip(r_np, 0.0, 1.0)
            else:
                raise ValueError(f"Unsupported interaction op '{spec.op}'.")

            out_features[spec.name] = pd.DataFrame(
                res_np, index=idx, columns=out_cols, dtype=np.float64
            )
            out_meta[spec.name] = FeatureMeta(
                name=spec.name,
                scope=out_scope,
                role=spec.role,
                source=self.source,
                frequency=self.frequency,
                is_causal=True,
                requires_fit=False,
                dependencies=(spec.left, spec.right),
            )

        return self._attach(data, features=out_features, metadata=out_meta)


__all__ = ["InteractionSpec", "InteractionTransformer"]
