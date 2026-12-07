"""Three-tier feature metadata and relational tensor contracts for PyAlloq."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
from scipy import sparse


class FeatureScope(str, Enum):
    """Shape contract tier for features stored in ``MarketData``."""

    ASSET = "asset"  # (T, N) aligned to prices.index x assets
    MACRO = "macro"  # (T, K) aligned to prices.index x K macro channels
    RELATIONAL = "relational"  # (T, N, N) pairwise/graph matrices


class FeatureRole(str, Enum):
    """Mathematical/economic role guiding downstream consumers and pruning."""

    ALPHA = "alpha"
    RISK = "risk"
    REGIME = "regime"
    LIQUIDITY = "liquidity"
    COST = "cost"
    STALENESS = "staleness"
    EVENT = "event"
    CONTEXT = "context"
    RELATIONAL = "relational"


@dataclass(frozen=True, slots=True)
class FeatureMeta:
    """Provenance, scope, role, and causality metadata for a ``MarketData`` feature."""

    name: str
    scope: FeatureScope = FeatureScope.ASSET
    role: FeatureRole = FeatureRole.ALPHA
    source: str = ""
    frequency: str = "daily"
    is_causal: bool = True
    requires_fit: bool = False
    staleness_key: str | None = None
    dependencies: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()


def _coerce_timestamp(ts: pd.Timestamp | str) -> pd.Timestamp:
    parsed = pd.Timestamp(ts)
    if pd.isna(parsed):
        raise ValueError("RelationalTensor timestamp cannot be NaT/NaN.")
    return parsed


def _align_timestamp_to_index(
    ts: pd.Timestamp, ref_index: pd.DatetimeIndex
) -> pd.Timestamp:
    """Align tz-awareness of ``ts`` to match ``ref_index`` for safe comparisons."""
    if len(ref_index) == 0:
        return ts
    ref_tz = ref_index.tz
    if ref_tz is None and ts.tzinfo is not None:
        return ts.tz_convert("UTC").tz_localize(None)
    if ref_tz is not None and ts.tzinfo is None:
        return ts.tz_localize(ref_tz)
    if ref_tz is not None and ts.tzinfo is not None:
        return ts.tz_convert(ref_tz)
    return ts


def _to_dense_array(mat: Any, dtype: Any = np.float64) -> np.ndarray:
    if sparse.issparse(mat):
        arr = cast(Any, mat).toarray()
    else:
        arr = np.asarray(mat)
    return np.asarray(arr, dtype=dtype)


class RelationalTensor:
    """Timestamp-keyed container of ``(N, N)`` pairwise/graph matrices.

    Stores sparse or dense ``(N, N)`` snapshots keyed by snapshot timestamps so
    relational features (dynamic correlations, supply-chain graphs, Graph
    Laplacians, Diebold-Yilmaz spillover matrices) can be updated at arbitrary
    cadences and queried strictly causally without eagerly materializing a dense
    ``(T, N, N)`` array unless requested.
    """

    def __init__(
        self,
        matrices: Mapping[pd.Timestamp | str, Any],
        assets: Sequence[str],
        *,
        name: str = "",
        directed: bool = False,
    ) -> None:
        self._assets: tuple[str, ...] = tuple(str(a) for a in assets)
        n_assets = len(self._assets)
        self._name = str(name)
        self._directed = bool(directed)

        normalized: dict[pd.Timestamp, Any] = {}
        ref_tz: Any = None
        for raw_ts, mat in matrices.items():
            ts = _coerce_timestamp(raw_ts)
            if not normalized:
                ref_tz = ts.tzinfo
            elif ref_tz is None and ts.tzinfo is not None:
                ts = ts.tz_convert("UTC").tz_localize(None)
            elif ref_tz is not None and ts.tzinfo is None:
                ts = ts.tz_localize(ref_tz)
            elif ref_tz is not None and ts.tzinfo is not None:
                ts = ts.tz_convert(ref_tz)

            shape = getattr(mat, "shape", None)
            if shape is None and not sparse.issparse(mat):
                mat = np.asarray(mat, dtype=np.float64)
                shape = mat.shape
            if shape != (n_assets, n_assets):
                raise ValueError(
                    f"RelationalTensor '{self._name}' matrix at {ts} has shape {shape}, "
                    f"expected {(n_assets, n_assets)}."
                )
            normalized[ts] = mat.copy() if hasattr(mat, "copy") else np.array(mat)

        sorted_items = sorted(normalized.items(), key=lambda kv: kv[0])
        self._timestamps = pd.DatetimeIndex([k for k, _ in sorted_items])
        self._matrices: dict[pd.Timestamp, Any] = dict(sorted_items)

    @property
    def timestamps(self) -> pd.DatetimeIndex:
        return self._timestamps

    @property
    def assets(self) -> tuple[str, ...]:
        return self._assets

    @property
    def n_assets(self) -> int:
        return len(self._assets)

    @property
    def name(self) -> str:
        return self._name

    @property
    def directed(self) -> bool:
        return self._directed

    def __len__(self) -> int:
        return len(self._timestamps)

    def at(
        self,
        ts: pd.Timestamp | str,
        *,
        mode: Literal["asof", "exact"] = "asof",
        as_dense: bool = True,
    ) -> np.ndarray | Any:
        """Look up the ``(N, N)`` matrix at ``ts`` strictly causally."""
        if len(self._timestamps) == 0:
            raise KeyError(f"RelationalTensor '{self._name}' is empty.")

        query_ts = _align_timestamp_to_index(_coerce_timestamp(ts), self._timestamps)
        if mode == "exact":
            if query_ts not in self._matrices:
                raise KeyError(
                    f"Exact snapshot {query_ts} not found in RelationalTensor '{self._name}'."
                )
            mat = self._matrices[query_ts]
        elif mode == "asof":
            idx = int(self._timestamps.searchsorted(query_ts, side="right")) - 1
            if idx < 0:
                raise KeyError(
                    f"No causal snapshot <= {query_ts} in RelationalTensor '{self._name}'."
                )
            snap_ts = self._timestamps[idx]
            mat = self._matrices[snap_ts]
        else:
            raise ValueError(f"Unsupported lookup mode '{mode}'.")

        if as_dense:
            return _to_dense_array(mat, dtype=np.float64)
        return mat

    def slice_time(
        self,
        end_date: pd.Timestamp | str,
        lookback: int | None = None,
        start_date: pd.Timestamp | str | None = None,
    ) -> RelationalTensor:
        """Return a causally sliced ``RelationalTensor`` containing no snapshots > ``end_date``."""
        if len(self._timestamps) == 0:
            return RelationalTensor(
                {}, self._assets, name=self._name, directed=self._directed
            )

        end_ts = _align_timestamp_to_index(
            _coerce_timestamp(end_date), self._timestamps
        )
        valid_ts = self._timestamps[self._timestamps <= end_ts]
        if len(valid_ts) == 0:
            return RelationalTensor(
                {}, self._assets, name=self._name, directed=self._directed
            )

        if start_date is not None:
            start_ts = _align_timestamp_to_index(
                _coerce_timestamp(start_date), self._timestamps
            )
            in_range = valid_ts[valid_ts >= start_ts]
            prior = valid_ts[valid_ts < start_ts]
            selected: list[pd.Timestamp] = []
            if len(prior) > 0:
                selected.append(prior[-1])
            selected.extend(in_range.tolist())
        elif lookback is not None and lookback > 0:
            selected = valid_ts[-int(lookback) :].tolist()
        else:
            selected = valid_ts.tolist()

        sliced_map: dict[pd.Timestamp | str, Any] = {
            ts: self._matrices[ts] for ts in selected
        }
        return RelationalTensor(
            sliced_map, self._assets, name=self._name, directed=self._directed
        )

    def to_dense(
        self,
        index: pd.DatetimeIndex,
        *,
        dtype: Any = np.float32,
        max_bytes: int = 512 * 1024 * 1024,
        fill_value: float = 0.0,
    ) -> np.ndarray:
        """Materialize dense ``(T, N, N)`` array aligned causally onto ``index``."""
        t_len = len(index)
        n = self.n_assets
        itemsize = int(np.dtype(dtype).itemsize)
        est_bytes = t_len * n * n * itemsize
        if est_bytes > max_bytes:
            raise MemoryError(
                f"Materializing dense RelationalTensor '{self._name}' of shape "
                f"({t_len}, {n}, {n}) requires {est_bytes} bytes, exceeding max_bytes={max_bytes}."
            )

        out = np.full((t_len, n, n), fill_value, dtype=dtype)
        if t_len == 0 or len(self._timestamps) == 0:
            return out

        dense_snaps = [
            _to_dense_array(self._matrices[ts], dtype=dtype) for ts in self._timestamps
        ]
        for i, raw_ts in enumerate(index):
            q_ts = _align_timestamp_to_index(
                _coerce_timestamp(raw_ts), self._timestamps
            )
            snap_idx = int(self._timestamps.searchsorted(q_ts, side="right")) - 1
            if snap_idx >= 0:
                out[i] = dense_snaps[snap_idx]
        return out

    def reindex_assets(
        self, new_assets: Sequence[str], *, fill_value: float = 0.0
    ) -> RelationalTensor:
        """Align all ``(N, N)`` matrices to a new ordered asset universe."""
        target_assets = tuple(str(a) for a in new_assets)
        old_pos = {a: i for i, a in enumerate(self._assets)}
        n_new = len(target_assets)
        src_indices = [old_pos[a] for a in target_assets if a in old_pos]
        dst_indices = [j for j, a in enumerate(target_assets) if a in old_pos]

        reindexed: dict[pd.Timestamp | str, Any] = {}
        for ts in self._timestamps:
            old_dense = _to_dense_array(self._matrices[ts], dtype=np.float64)
            new_mat = np.full((n_new, n_new), fill_value, dtype=np.float64)
            if src_indices:
                sub = old_dense[np.ix_(src_indices, src_indices)]
                new_mat[np.ix_(dst_indices, dst_indices)] = sub
            reindexed[ts] = new_mat

        return RelationalTensor(
            reindexed, target_assets, name=self._name, directed=self._directed
        )


__all__ = [
    "FeatureMeta",
    "FeatureRole",
    "FeatureScope",
    "RelationalTensor",
]
