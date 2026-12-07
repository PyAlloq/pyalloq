"""Shared causal feature-panel extraction for high-dimensional classical allocators."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureRole, FeatureScope


@dataclass
class FeaturePanel:
    """Strictly causal historical panel (T, N, K) and decision-date cross-section (N, K)."""

    returns: pd.DataFrame
    assets: list[str]
    active_assets: list[str]
    active_mask: np.ndarray
    feature_names: list[str]
    X_hist: np.ndarray
    X_decision: np.ndarray


def resolve_active_assets(
    data: MarketData,
    cov_matrix: pd.DataFrame | None = None,
    tickers: Sequence[str] | None = None,
) -> tuple[list[str], list[str], np.ndarray]:
    """Identify tradable/finite assets from MarketData and optional covariance matrix."""
    if cov_matrix is not None and len(cov_matrix.columns) > 0:
        all_assets = [str(c) for c in cov_matrix.columns]
    elif data.assets:
        all_assets = [str(a) for a in data.assets]
    elif data.prices is not None and len(data.prices.columns) > 0:
        all_assets = [str(c) for c in data.prices.columns]
    elif tickers:
        all_assets = [str(t) for t in tickers]
    else:
        raise ValueError("Cannot resolve asset universe from MarketData or cov_matrix.")

    active_mask = np.ones(len(all_assets), dtype=bool)
    if cov_matrix is not None:
        cov_aligned = cov_matrix.reindex(index=all_assets, columns=all_assets)
        diag_vals = np.diag(np.asarray(cov_aligned.values, dtype=np.float64))
        not_sentinel = np.isfinite(diag_vals) & (diag_vals > 0.0) & (diag_vals < 1e4)
        tradable_attr = cov_matrix.attrs.get("tradability_mask")
        if tradable_attr is not None and len(tradable_attr) == len(cov_matrix.columns):
            attr_series = pd.Series(
                np.asarray(tradable_attr, dtype=bool),
                index=[str(c) for c in cov_matrix.columns],
            ).reindex(all_assets, fill_value=True)
            active_mask &= attr_series.to_numpy(dtype=bool)
        active_mask &= not_sentinel

    if data is not None and data.prices is not None and len(data.prices) > 0:
        latest_p = data.prices.reindex(columns=all_assets).iloc[-1]
        p_vals = latest_p.to_numpy(dtype=np.float64)
        active_mask &= (
            latest_p.notna().to_numpy(dtype=bool) & np.isfinite(p_vals) & (p_vals > 0.0)
        )

    if not np.any(active_mask):
        active_mask = np.ones(len(all_assets), dtype=bool)

    active_assets = [a for a, is_act in zip(all_assets, active_mask) if is_act]
    return all_assets, active_assets, active_mask


def expand_active_weights(
    active_weights: np.ndarray | pd.Series,
    active_assets: Sequence[str],
    all_assets: Sequence[str],
) -> pd.Series:
    """Expand weights solved on active assets back to the full asset index."""
    if isinstance(active_weights, pd.Series):
        ser = active_weights.reindex(list(active_assets)).fillna(0.0).astype(float)
    else:
        ser = pd.Series(
            np.asarray(active_weights, dtype=np.float64),
            index=list(active_assets),
            dtype=float,
        )
    return ser.reindex(list(all_assets), fill_value=0.0).astype(float)


def _standardize_cross_section(
    df: pd.DataFrame,
    standardize: Literal["zscore", "rank", "none"],
    clip_std: float,
) -> pd.DataFrame:
    """Cross-sectionally standardize a (T x N_active) feature DataFrame."""
    clean = df.replace([np.inf, -np.inf], np.nan)
    if standardize == "none":
        return clean.fillna(0.0).astype(np.float64)

    n_cols = clean.shape[1]
    if n_cols <= 1:
        return pd.DataFrame(
            0.0, index=clean.index, columns=clean.columns, dtype=np.float64
        )

    if standardize == "rank":
        ranked = clean.rank(axis=1, pct=True, method="average")
        centered = 2.0 * ranked - 1.0
        row_means = centered.mean(axis=1)
        return centered.sub(row_means, axis=0).fillna(0.0).astype(np.float64)

    if standardize == "zscore":
        row_mean = clean.mean(axis=1)
        row_std = clean.std(axis=1, ddof=1).replace(0.0, np.nan)
        z = clean.sub(row_mean, axis=0).div(row_std, axis=0).fillna(0.0)
        if clip_std > 0.0:
            z = z.clip(lower=-clip_std, upper=clip_std)
            # Re-demean after clipping so sum_i z_{i,t} == 0 holds exactly.
            z = z.sub(z.mean(axis=1), axis=0).fillna(0.0)
        return z.astype(np.float64)

    raise ValueError(
        f"Unsupported standardize mode '{standardize}'. Choose 'zscore', 'rank', or 'none'."
    )


def _infer_scope(
    data: MarketData,
    key: str,
    df: pd.DataFrame,
    active_assets: Sequence[str],
) -> FeatureScope:
    if key in data.feature_metadata:
        return data.feature_metadata[key].scope
    cols = {str(c) for c in df.columns}
    if len(active_assets) > 0 and cols.issuperset(set(active_assets)):
        return FeatureScope.ASSET
    return FeatureScope.MACRO


def _normalize_roles(
    feature_roles: Sequence[FeatureRole | str] | None,
) -> set[str] | None:
    if feature_roles is None:
        return None
    out: set[str] = set()
    for role in feature_roles:
        out.add(role.value if isinstance(role, FeatureRole) else str(role).lower())
    return out


def extract_feature_panel(
    data: MarketData,
    *,
    features: Mapping[str, pd.DataFrame] | None = None,
    cov_matrix: pd.DataFrame | None = None,
    tickers: Sequence[str] | None = None,
    feature_keys: Sequence[str] | None = None,
    feature_roles: Sequence[FeatureRole | str] | None = None,
    standardize: Literal["zscore", "rank", "none"] = "zscore",
    include_macro_interactions: bool = False,
    macro_keys: Sequence[str] | None = None,
    clip_std: float = 5.0,
    allow_empty: bool = False,
) -> FeaturePanel:
    """Extract strictly causal (T, N, K) historical features and unlagged (N, K) decision features.

    Historical panel row `t` corresponds to features observed at `t - 1` aligned to
    `returns.iloc[t]`, while `X_decision` holds the unlagged latest cross-section at
    `data.prices.index[-1]`.
    """
    all_assets, active_assets, active_mask = resolve_active_assets(
        data, cov_matrix=cov_matrix, tickers=tickers
    )
    prices_active = data.prices.reindex(columns=active_assets).astype(np.float64)
    returns = prices_active.pct_change().dropna()
    t_len = len(returns)
    n_active = len(active_assets)

    feat_map: dict[str, pd.DataFrame] = dict(data.features)
    if features is not None:
        feat_map.update(features)

    allowed_keys = set(feature_keys) if feature_keys is not None else None
    allowed_roles = _normalize_roles(feature_roles)
    allowed_macro = set(macro_keys) if macro_keys is not None else None

    asset_names: list[str] = []
    hist_blocks: list[np.ndarray] = []
    decision_cols: list[np.ndarray] = []

    macro_dfs: list[tuple[str, pd.DataFrame]] = []

    for key, raw_df in feat_map.items():
        if not isinstance(raw_df, pd.DataFrame) or raw_df.empty:
            continue
        scope = _infer_scope(data, key, raw_df, active_assets)

        if scope == FeatureScope.MACRO:
            if allowed_macro is None or key in allowed_macro:
                macro_dfs.append((key, raw_df))
            continue
        if scope != FeatureScope.ASSET:
            continue

        if allowed_keys is not None and key not in allowed_keys:
            continue
        if allowed_roles is not None:
            meta = data.feature_metadata.get(key)
            if meta is None or meta.role.value.lower() not in allowed_roles:
                continue

        aligned = raw_df.reindex(index=prices_active.index, columns=active_assets)
        z_df = _standardize_cross_section(
            aligned, standardize=standardize, clip_std=clip_std
        )

        hist_arr = (
            z_df.shift(1)
            .reindex(index=returns.index, columns=active_assets)
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
        )
        dec_arr = (
            z_df.iloc[-1].reindex(active_assets).fillna(0.0).to_numpy(dtype=np.float64)
        )

        asset_names.append(str(key))
        hist_blocks.append(hist_arr)
        decision_cols.append(dec_arr)

    if include_macro_interactions and hist_blocks and macro_dfs:
        base_names = list(asset_names)
        base_hist = list(hist_blocks)
        base_dec = list(decision_cols)

        for macro_name, macro_raw in macro_dfs:
            m_aligned = macro_raw.reindex(index=prices_active.index).ffill().fillna(0.0)
            for col in m_aligned.columns:
                series = m_aligned[col].astype(np.float64)
                exp_mean = series.expanding(min_periods=5).mean()
                exp_std = (
                    series.expanding(min_periods=5).std(ddof=1).replace(0.0, np.nan)
                )
                z_macro = ((series - exp_mean) / exp_std).fillna(0.0)
                if clip_std > 0.0:
                    z_macro = z_macro.clip(lower=-clip_std, upper=clip_std)

                m_hist = (
                    z_macro.shift(1)
                    .reindex(returns.index)
                    .fillna(0.0)
                    .to_numpy(dtype=np.float64)[:, None]
                )
                m_dec = float(z_macro.iloc[-1]) if len(z_macro) > 0 else 0.0

                for f_name, f_hist, f_dec in zip(base_names, base_hist, base_dec):
                    asset_names.append(f"{f_name}__x__{macro_name}:{col}")
                    hist_blocks.append(f_hist * m_hist)
                    decision_cols.append(f_dec * m_dec)

    if not hist_blocks:
        if not allow_empty:
            raise ValueError(
                "No matching ASSET-scoped features found in MarketData.features or `features`."
            )
        return FeaturePanel(
            returns=returns,
            assets=all_assets,
            active_assets=active_assets,
            active_mask=active_mask,
            feature_names=[],
            X_hist=np.zeros((t_len, n_active, 0), dtype=np.float64),
            X_decision=np.zeros((n_active, 0), dtype=np.float64),
        )

    x_hist = np.stack(hist_blocks, axis=-1)  # (T, N_active, K)
    x_decision = np.column_stack(decision_cols)  # (N_active, K)

    return FeaturePanel(
        returns=returns,
        assets=all_assets,
        active_assets=active_assets,
        active_mask=active_mask,
        feature_names=asset_names,
        X_hist=x_hist,
        X_decision=x_decision,
    )
