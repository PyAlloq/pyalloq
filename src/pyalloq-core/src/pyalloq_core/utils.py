import re
import warnings

import numpy as np
import pandas as pd

from .enums import DataFrequency

_OFFSET_TOKEN_RE = re.compile(r"^(\d*)([A-Za-z]+)(?:-.*)?$")
_YEARLY_CODES = frozenset(
    {"Y", "YE", "YS", "A", "AE", "AS", "BY", "BYE", "BYS", "BA", "BAS"}
)
_QUARTERLY_CODES = frozenset({"Q", "QE", "QS", "BQ", "BQE", "BQS"})
_MONTHLY_CODES = frozenset({"M", "ME", "MS", "BM", "BME", "BMS", "CBME", "CBMS"})
_SEMI_MONTHLY_CODES = frozenset({"SM", "SME", "SMS"})
_WEEKLY_CODES = frozenset({"W"})
_BDAY_CODES = frozenset({"B", "C", "CB"})
_CAL_DAY_CODES = frozenset({"D"})
_INTRADAY_CODES = frozenset(
    {"h", "H", "bh", "BH", "min", "T", "s", "S", "ms", "L", "us", "U", "ns", "N"}
)


def _intraday_annualization(
    idx: pd.DatetimeIndex, median_days: float | None = None
) -> float:
    has_weekends = bool((idx.dayofweek >= 5).any())
    days_per_year = 365.0 if has_weekends else 252.0
    unique_dates = idx.normalize().unique()
    if len(unique_dates) >= 2:
        counts = pd.Series(1, index=idx).groupby(idx.normalize()).sum()
        bars_per_day = float(counts.median())
        if bars_per_day >= 1.0:
            return bars_per_day * days_per_year
    if median_days is None:
        diffs_ns = np.diff(idx.to_numpy(dtype="datetime64[ns]")).astype(np.int64)
        diffs_days = diffs_ns.astype(np.float64) / 86_400_000_000_000.0
        pos_days = diffs_days[diffs_days > 0.0]
        median_days = float(np.median(pos_days)) if len(pos_days) > 0 else 1.0
    step_s = max(median_days * 86_400.0, 1e-9)
    span_s = float((idx[-1] - idx[0]).total_seconds())
    session_s = 86_400.0 if (has_weekends or span_s > 12.0 * 3600.0) else 23_400.0
    bars_per_day = max(1.0, session_s / step_s)
    return bars_per_day * days_per_year


def _parse_offset_annualization(freq_str: str, idx: pd.DatetimeIndex) -> float | None:
    match = _OFFSET_TOKEN_RE.match(freq_str.strip())
    if not match:
        return None
    mult_str, code = match.groups()
    mult = int(mult_str) if mult_str else 1
    if mult <= 0:
        mult = 1
    if code in _INTRADAY_CODES:
        return _intraday_annualization(idx)
    code_u = code.upper()
    if code_u in _YEARLY_CODES:
        return 1.0 / mult
    if code_u in _QUARTERLY_CODES:
        return 4.0 / mult
    if code_u in _MONTHLY_CODES:
        return 12.0 / mult
    if code_u in _SEMI_MONTHLY_CODES:
        return 24.0 / mult
    if code_u in _WEEKLY_CODES:
        return 52.0 / mult
    if code_u in _BDAY_CODES:
        return 252.0 / mult
    if code_u in _CAL_DAY_CODES:
        if len(idx) < 7 and not bool((idx.dayofweek >= 5).any()):
            return 252.0 / mult
        return 365.0 / mult
    return None


def cov_to_corr(cov: np.ndarray) -> np.ndarray:
    """Helper to convert covariance matrix to correlation matrix."""
    vols = np.sqrt(np.diag(cov))
    outer_vols = np.outer(vols, vols)
    corr = cov / outer_vols
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def nearest_psd(mat: np.ndarray, min_eig: float = 1e-10) -> np.ndarray:
    """Symmetrize a matrix and project it onto the positive semi-definite cone."""
    arr = np.asarray(mat, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    sym = 0.5 * (arr + arr.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    clipped = np.maximum(eigvals, min_eig)
    psd = eigvecs @ np.diag(clipped) @ eigvecs.T
    psd = 0.5 * (psd + psd.T)
    return psd


def compute_clean_returns(
    prices: pd.DataFrame,
    *,
    log_returns: bool = False,
    warn_missing: bool = False,
    context: str = "",
) -> pd.DataFrame:
    """Compute returns without forward-filling missing quotes or dropping valid days.

    Drops only rows where every asset return is NaN, plus any ``gap_boundary_dates``
    recorded in ``prices.attrs`` by non-contiguous CV splitters.
    """
    raw = prices.pct_change(fill_method=None)
    if log_returns:
        raw = pd.DataFrame(
            np.log1p(raw.to_numpy(dtype=np.float64)),
            index=raw.index,
            columns=raw.columns,
        )

    gap_dates = prices.attrs.get("gap_boundary_dates")
    if gap_dates:
        drop_idx = pd.DatetimeIndex(gap_dates)
        raw = raw.loc[~raw.index.isin(drop_idx)]

    if warn_missing and len(prices) > 1:
        n_missing = int(prices.isna().sum().sum())
        if n_missing > 0:
            cols_missing = [str(c) for c in prices.columns[prices.isna().any()]]
            prefix = f"{context}: " if context else ""
            warnings.warn(
                f"{prefix}Detected {n_missing} missing price observation(s) across "
                f"{cols_missing[:5]}{'...' if len(cols_missing) > 5 else ''}. "
                "Using pairwise non-NaN returns without implicit forward-filling.",
                UserWarning,
                stacklevel=2,
            )

    return raw.dropna(how="all")


def detect_frozen_assets(
    prices: pd.DataFrame,
    min_stale_steps: int = 15,
) -> list[str]:
    """Identify columns whose trailing ``min_stale_steps`` valid quotes are strictly flat.

    Returns an empty list when *all* assets in ``prices`` are flat (e.g. synthetic
    constant-price test fixtures) so valid analytical tests are never flagged.
    """
    if prices.empty or len(prices) < min_stale_steps:
        return []

    non_constant_count = 0
    frozen: list[str] = []
    for col in prices.columns:
        valid = prices[col].dropna()
        if len(valid) < min_stale_steps:
            continue
        vals = valid.to_numpy(dtype=np.float64)
        if np.nanstd(vals) > 1e-12:
            non_constant_count += 1
        tail = vals[-min_stale_steps:]
        if np.nanstd(tail) <= 1e-12:
            frozen.append(str(col))

    if non_constant_count == 0:
        return []
    return frozen


def resolve_annualization_factor(
    returns: pd.DataFrame | pd.Series | pd.Index | None = None,
    frequency: DataFrequency | str | float | None = None,
) -> float:
    """
    Determine annualization factor from ``DataFrequency``, numeric override, string label,
    or inferred ``DatetimeIndex`` cadence (with median day-gap fallback for holiday-gapped
    calendars where ``pd.infer_freq`` returns ``None``).
    """
    if isinstance(frequency, DataFrequency):
        return float(frequency.value)
    if isinstance(frequency, (int, float)):
        return float(frequency)
    if isinstance(frequency, str):
        key = frequency.strip().upper()
        try:
            return float(DataFrequency[key].value)
        except KeyError:
            alias_map = {
                "D": 252.0,
                "B": 252.0,
                "CRYPTO": 365.0,
                "CRYPTO_DAILY": 365.0,
                "W": 52.0,
                "M": 12.0,
                "ME": 12.0,
                "MS": 12.0,
                "Q": 4.0,
                "QE": 4.0,
                "QS": 4.0,
                "QUARTERLY": 4.0,
                "A": 1.0,
                "Y": 1.0,
                "YE": 1.0,
                "YS": 1.0,
                "ANNUAL": 1.0,
                "YEARLY": 1.0,
            }
            if key in alias_map:
                return alias_map[key]

    idx = (
        returns
        if isinstance(returns, pd.Index)
        else (returns.index if returns is not None else None)
    )
    if isinstance(idx, pd.DatetimeIndex) and len(idx) >= 2:
        if len(idx) >= 3:
            inferred = pd.infer_freq(idx)
            if inferred:
                parsed = _parse_offset_annualization(inferred, idx)
                if parsed is not None:
                    return parsed

        diffs_ns = np.diff(idx.to_numpy(dtype="datetime64[ns]")).astype(np.int64)
        diffs_days = diffs_ns.astype(np.float64) / 86_400_000_000_000.0
        pos_days = diffs_days[diffs_days > 0.0]
        if len(pos_days) > 0:
            median_days = float(np.median(pos_days))
            if median_days < 0.5:
                return _intraday_annualization(idx, median_days=median_days)
            if median_days >= 250.0:
                return 1.0
            if median_days >= 60.0:
                return 4.0
            if median_days >= 20.0:
                return float(DataFrequency.MONTHLY.value)
            if median_days >= 5.0:
                return float(DataFrequency.WEEKLY.value)
            weekend_frac = float((idx.dayofweek >= 5).mean())
            if weekend_frac >= 0.15 and median_days <= 1.5:
                return float(DataFrequency.CRYPTO_DAILY.value)
            return float(DataFrequency.DAILY.value)

    return float(DataFrequency.DAILY.value)
