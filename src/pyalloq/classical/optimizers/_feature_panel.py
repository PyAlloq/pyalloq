"""Shared causal 3D feature-panel and 2D cross-sectional snapshot extraction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureRole, FeatureScope

_RESERVED_CS_COLUMNS = frozenset({"sector", "market_cap"})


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


@dataclass
class CrossSectionalSnapshot:
    """Decision-date 2D cross-sectional feature matrix (N, K) requiring no return history."""

    assets: list[str]
    active_assets: list[str]
    active_mask: np.ndarray
    feature_names: list[str]
    X_decision: np.ndarray
    source: Literal["3d_panel", "2d_dataframe", "cross_sectional", "empty"]


def resolve_active_assets(
    data: MarketData,
    cov_matrix: pd.DataFrame | None = None,
    tickers: Sequence[str] | None = None,
    features: Mapping[str, pd.DataFrame] | pd.DataFrame | None = None,
) -> tuple[list[str], list[str], np.ndarray]:
    """Identify tradable/finite assets from MarketData, optional covariance, or 2D snapshot."""
    if cov_matrix is not None and len(cov_matrix.columns) > 0:
        all_assets = [str(c) for c in cov_matrix.columns]
    elif data is not None and data.assets:
        all_assets = [str(a) for a in data.assets]
    elif data is not None and data.prices is not None and len(data.prices.columns) > 0:
        all_assets = [str(c) for c in data.prices.columns]
    elif isinstance(features, pd.DataFrame) and len(features.index) > 0:
        all_assets = [str(i) for i in features.index]
    elif (
        data is not None
        and data.cross_sectional is not None
        and len(data.cross_sectional.index) > 0
    ):
        all_assets = [str(i) for i in data.cross_sectional.index]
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


def _apply_directions(
    arr: np.ndarray,
    feature_names: Sequence[str],
    feature_directions: Mapping[str, int] | None,
) -> np.ndarray:
    """Flip feature columns where direction < 0 so positive consistently means bullish."""
    if not feature_directions or arr.size == 0:
        return arr
    signs = np.array(
        [
            -1.0 if float(feature_directions.get(name, 1)) < 0.0 else 1.0
            for name in feature_names
        ],
        dtype=np.float64,
    )
    if arr.ndim == 2:
        return arr * signs[None, :]
    if arr.ndim == 3:
        return arr * signs[None, None, :]
    return arr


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


def _standardize_2d_snapshot_df(
    df_2d: pd.DataFrame,
    active_assets: Sequence[str],
    feature_keys: Sequence[str] | None,
    standardize: Literal["zscore", "rank", "none"],
    clip_std: float,
    *,
    exclude_reserved: bool = False,
) -> tuple[list[str], np.ndarray]:
    """Standardize an (N, K) cross-sectional DataFrame across `active_assets`."""
    allowed_keys = set(feature_keys) if feature_keys is not None else None
    numeric_cols: list[str] = []
    for col in df_2d.columns:
        col_str = str(col)
        if (
            exclude_reserved
            and col_str in _RESERVED_CS_COLUMNS
            and (allowed_keys is None or col_str not in allowed_keys)
        ):
            continue
        if allowed_keys is not None and col_str not in allowed_keys:
            continue
        if pd.api.types.is_numeric_dtype(df_2d[col]):
            numeric_cols.append(col_str)

    if not numeric_cols:
        return [], np.zeros((len(active_assets), 0), dtype=np.float64)

    aligned = df_2d[numeric_cols].reindex(index=list(active_assets)).astype(np.float64)
    # Transpose to (K, N) so _standardize_cross_section standardizes across assets (axis=1)
    z_kn = _standardize_cross_section(
        aligned.T, standardize=standardize, clip_std=clip_std
    )
    return numeric_cols, z_kn.T.to_numpy(dtype=np.float64)


def extract_cross_sectional_snapshot(
    data: MarketData,
    *,
    features: Mapping[str, pd.DataFrame] | pd.DataFrame | None = None,
    cov_matrix: pd.DataFrame | None = None,
    tickers: Sequence[str] | None = None,
    feature_keys: Sequence[str] | None = None,
    feature_roles: Sequence[FeatureRole | str] | None = None,
    feature_directions: Mapping[str, int] | None = None,
    standardize: Literal["zscore", "rank", "none"] = "zscore",
    clip_std: float = 5.0,
    allow_empty: bool = False,
) -> CrossSectionalSnapshot:
    """Extract a 2D (N_active, K) feature snapshot without requiring historical returns.

    Supports:
    - A 2D `pd.DataFrame` `(N, K)` passed via `features=`
    - A 3D feature dictionary via `features=` or `data.features` (using the latest row)
    - Numeric columns in `data.cross_sectional` (excluding `sector` and `market_cap`
      unless explicitly named in `feature_keys`)
    """
    all_assets, active_assets, active_mask = resolve_active_assets(
        data, cov_matrix=cov_matrix, tickers=tickers, features=features
    )
    n_active = len(active_assets)

    # 1. Explicit 2D snapshot DataFrame passed directly
    if isinstance(features, pd.DataFrame):
        names, x_dec = _standardize_2d_snapshot_df(
            features,
            active_assets=active_assets,
            feature_keys=feature_keys,
            standardize=standardize,
            clip_std=clip_std,
            exclude_reserved=False,
        )
        x_dec = _apply_directions(x_dec, names, feature_directions)
        if not names and not allow_empty:
            raise ValueError(
                "2D `features` DataFrame contained no matching numeric columns."
            )
        return CrossSectionalSnapshot(
            assets=all_assets,
            active_assets=active_assets,
            active_mask=active_mask,
            feature_names=names,
            X_decision=x_dec,
            source="2d_dataframe" if names else "empty",
        )

    # 2. 3D feature dict (`features=` or `data.features`)
    feat_map: dict[str, pd.DataFrame] = dict(data.features)
    if isinstance(features, Mapping):
        feat_map.update(features)

    allowed_keys = set(feature_keys) if feature_keys is not None else None
    allowed_roles = _normalize_roles(feature_roles)

    names_3d: list[str] = []
    cols_3d: list[np.ndarray] = []
    for key, raw_df in feat_map.items():
        if not isinstance(raw_df, pd.DataFrame) or raw_df.empty:
            continue
        if _infer_scope(data, key, raw_df, active_assets) != FeatureScope.ASSET:
            continue
        if allowed_keys is not None and key not in allowed_keys:
            continue
        if allowed_roles is not None:
            meta = data.feature_metadata.get(key)
            if meta is None or meta.role.value.lower() not in allowed_roles:
                continue

        latest_row = raw_df.iloc[[-1]].reindex(columns=active_assets)
        z_row = _standardize_cross_section(
            latest_row, standardize=standardize, clip_std=clip_std
        )
        names_3d.append(str(key))
        cols_3d.append(z_row.iloc[0].to_numpy(dtype=np.float64))

    if names_3d:
        x_dec = _apply_directions(
            np.column_stack(cols_3d), names_3d, feature_directions
        )
        return CrossSectionalSnapshot(
            assets=all_assets,
            active_assets=active_assets,
            active_mask=active_mask,
            feature_names=names_3d,
            X_decision=x_dec,
            source="3d_panel",
        )

    # 3. Cross-sectional DataFrame fallback (`data.cross_sectional`)
    if data.cross_sectional is not None and not data.cross_sectional.empty:
        names_cs, x_dec_cs = _standardize_2d_snapshot_df(
            data.cross_sectional,
            active_assets=active_assets,
            feature_keys=feature_keys,
            standardize=standardize,
            clip_std=clip_std,
            exclude_reserved=True,
        )
        if names_cs:
            x_dec_cs = _apply_directions(x_dec_cs, names_cs, feature_directions)
            return CrossSectionalSnapshot(
                assets=all_assets,
                active_assets=active_assets,
                active_mask=active_mask,
                feature_names=names_cs,
                X_decision=x_dec_cs,
                source="cross_sectional",
            )

    if not allow_empty:
        raise ValueError(
            "No matching ASSET-scoped features found in `features`, `MarketData.features`, "
            "or `MarketData.cross_sectional`."
        )
    return CrossSectionalSnapshot(
        assets=all_assets,
        active_assets=active_assets,
        active_mask=active_mask,
        feature_names=[],
        X_decision=np.zeros((n_active, 0), dtype=np.float64),
        source="empty",
    )


def extract_feature_panel(
    data: MarketData,
    *,
    features: Mapping[str, pd.DataFrame] | pd.DataFrame | None = None,
    cov_matrix: pd.DataFrame | None = None,
    tickers: Sequence[str] | None = None,
    feature_keys: Sequence[str] | None = None,
    feature_roles: Sequence[FeatureRole | str] | None = None,
    feature_directions: Mapping[str, int] | None = None,
    standardize: Literal["zscore", "rank", "none"] = "zscore",
    include_macro_interactions: bool = False,
    macro_keys: Sequence[str] | None = None,
    clip_std: float = 5.0,
    allow_empty: bool = False,
    require_returns: bool = True,
) -> FeaturePanel:
    """Extract strictly causal (T, N, K) historical features and unlagged (N, K) decision features.

    Historical panel row `t` corresponds to features observed at `t - 1` aligned to
    `returns.iloc[t]`, while `X_decision` holds the unlagged latest cross-section at
    `data.prices.index[-1]`. Also supports 2D `pd.DataFrame` snapshots and
    `data.cross_sectional` numeric columns when no 3D time-series features are present.
    """
    all_assets, active_assets, active_mask = resolve_active_assets(
        data, cov_matrix=cov_matrix, tickers=tickers, features=features
    )
    n_active = len(active_assets)

    if data.prices is not None and len(data.prices) >= 2:
        prices_active = data.prices.reindex(columns=active_assets).astype(np.float64)
        returns = prices_active.pct_change().dropna()
    elif not require_returns:
        prices_active = (
            data.prices.reindex(columns=active_assets).astype(np.float64)
            if data.prices is not None
            else pd.DataFrame(columns=active_assets, dtype=np.float64)
        )
        returns = pd.DataFrame(columns=active_assets, dtype=np.float64)
    else:
        raise ValueError(
            "MarketData must contain at least 2 price rows to compute returns."
        )

    t_len = len(returns)

    # Handle direct 2D DataFrame passed via `features`
    if isinstance(features, pd.DataFrame):
        snap = extract_cross_sectional_snapshot(
            data,
            features=features,
            cov_matrix=cov_matrix,
            tickers=tickers,
            feature_keys=feature_keys,
            feature_roles=feature_roles,
            feature_directions=feature_directions,
            standardize=standardize,
            clip_std=clip_std,
            allow_empty=allow_empty,
        )
        return FeaturePanel(
            returns=returns,
            assets=all_assets,
            active_assets=active_assets,
            active_mask=active_mask,
            feature_names=snap.feature_names,
            X_hist=np.zeros((t_len, n_active, 0), dtype=np.float64),
            X_decision=snap.X_decision,
        )

    feat_map: dict[str, pd.DataFrame] = dict(data.features)
    if isinstance(features, Mapping):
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

        target_index = (
            prices_active.index if len(prices_active.index) > 0 else raw_df.index
        )
        aligned = raw_df.reindex(index=target_index, columns=active_assets)
        z_df = _standardize_cross_section(
            aligned, standardize=standardize, clip_std=clip_std
        )

        hist_arr = (
            z_df.shift(1)
            .reindex(index=returns.index, columns=active_assets)
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
            if t_len > 0
            else np.zeros((0, n_active), dtype=np.float64)
        )
        dec_arr = (
            z_df.iloc[-1].reindex(active_assets).fillna(0.0).to_numpy(dtype=np.float64)
            if len(z_df) > 0
            else np.zeros(n_active, dtype=np.float64)
        )

        asset_names.append(str(key))
        hist_blocks.append(hist_arr)
        decision_cols.append(dec_arr)

    if (
        include_macro_interactions
        and hist_blocks
        and macro_dfs
        and len(prices_active.index) > 0
    ):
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
        # Check cross_sectional fallback if no 3D time-series features matched
        if data.cross_sectional is not None and not data.cross_sectional.empty:
            snap_cs = extract_cross_sectional_snapshot(
                data,
                cov_matrix=cov_matrix,
                tickers=tickers,
                feature_keys=feature_keys,
                feature_roles=feature_roles,
                feature_directions=feature_directions,
                standardize=standardize,
                clip_std=clip_std,
                allow_empty=True,
            )
            if snap_cs.feature_names:
                return FeaturePanel(
                    returns=returns,
                    assets=all_assets,
                    active_assets=active_assets,
                    active_mask=active_mask,
                    feature_names=snap_cs.feature_names,
                    X_hist=np.zeros((t_len, n_active, 0), dtype=np.float64),
                    X_decision=snap_cs.X_decision,
                )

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

    x_hist = _apply_directions(
        np.stack(hist_blocks, axis=-1), asset_names, feature_directions
    )
    x_decision = _apply_directions(
        np.column_stack(decision_cols), asset_names, feature_directions
    )

    return FeaturePanel(
        returns=returns,
        assets=all_assets,
        active_assets=active_assets,
        active_mask=active_mask,
        feature_names=asset_names,
        X_hist=x_hist,
        X_decision=x_decision,
    )
