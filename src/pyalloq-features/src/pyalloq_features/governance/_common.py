"""Shared candidate-resolution, copy-on-write filtering, and Spearman Rank-IC helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureRole, FeatureScope
from scipy.stats import rankdata


def resolve_candidate_keys(
    data: MarketData,
    candidate_keys: Sequence[str] | None = None,
    roles: Sequence[FeatureRole] | None = (FeatureRole.ALPHA,),
    exclude_keys: Sequence[str] = (),
) -> list[str]:
    """Resolve ordered ASSET-scope feature keys eligible for governance/pruning."""
    excl = set(exclude_keys)
    role_set = set(roles) if roles is not None else None
    keys_pool = (
        list(candidate_keys)
        if candidate_keys is not None
        else list(data.features.keys())
    )

    selected: list[str] = []
    for k in keys_pool:
        if k in excl or k not in data.features:
            continue
        if data.infer_feature_scope(k) != FeatureScope.ASSET:
            continue
        if role_set is not None and candidate_keys is None:
            meta = data.feature_metadata.get(k)
            if meta is not None and meta.role not in role_set:
                continue
        selected.append(k)
    return selected


def filter_market_data(data: MarketData, drop_keys: Sequence[str]) -> MarketData:
    """Return a copy-on-write ``MarketData`` with ``drop_keys`` removed."""
    drop_set = set(drop_keys)
    if not drop_set:
        return replace(
            data,
            features=dict(data.features),
            feature_metadata=dict(data.feature_metadata),
        )
    kept_features = {k: v for k, v in data.features.items() if k not in drop_set}
    kept_meta = {k: v for k, v in data.feature_metadata.items() if k not in drop_set}
    return replace(data, features=kept_features, feature_metadata=kept_meta)


def compute_purged_forward_returns(
    prices: pd.DataFrame,
    horizon: int,
    purge_gap: int | None = None,
) -> tuple[pd.DataFrame, int]:
    """Compute forward ``horizon`` returns and return strictly purged valid row count."""
    h = max(1, int(horizon))
    p = h if purge_gap is None else max(0, int(purge_gap))
    fwd = prices.shift(-h) / prices.clip(lower=1e-12) - 1.0
    valid_len = max(0, len(prices) - h - p)
    return fwd.iloc[:valid_len], valid_len


def spearman_cs_ic(
    feat_df: pd.DataFrame,
    fwd_ret_df: pd.DataFrame,
) -> tuple[float, float, float]:
    """Compute cross-sectional Spearman Rank-IC across aligned rows.

    Returns ``(mean_ic, std_ic, ic_ir)``.
    """
    aligned_f = feat_df.reindex(index=fwd_ret_df.index, columns=fwd_ret_df.columns)
    f_np = aligned_f.to_numpy(dtype=np.float64)
    r_np = fwd_ret_df.to_numpy(dtype=np.float64)

    ics: list[float] = []
    for t in range(f_np.shape[0]):
        xf = f_np[t]
        yf = r_np[t]
        mask = np.isfinite(xf) & np.isfinite(yf)
        if int(np.sum(mask)) < 3:
            continue
        xv = xf[mask]
        yv = yf[mask]
        if np.std(xv) < 1e-12 or np.std(yv) < 1e-12:
            continue
        rx = rankdata(xv)
        ry = rankdata(yv)
        rx_c = rx - np.mean(rx)
        ry_c = ry - np.mean(ry)
        denom = float(np.sqrt(np.sum(rx_c**2) * np.sum(ry_c**2)))
        if denom > 1e-12:
            ics.append(float(np.sum(rx_c * ry_c) / denom))

    if not ics:
        return 0.0, 0.0, 0.0
    arr = np.asarray(ics, dtype=np.float64)
    mean_ic = float(np.mean(arr))
    std_ic = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    ic_ir = float(mean_ic / (std_ic + 1e-8))
    return mean_ic, std_ic, ic_ir


__all__ = [
    "compute_purged_forward_returns",
    "filter_market_data",
    "resolve_candidate_keys",
    "spearman_cs_ic",
]
