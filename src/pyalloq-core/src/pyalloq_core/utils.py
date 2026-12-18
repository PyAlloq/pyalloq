import numpy as np
import pandas as pd

from .enums import DataFrequency


def cov_to_corr(cov: np.ndarray) -> np.ndarray:
    """Helper to convert covariance matrix to correlation matrix."""
    vols = np.sqrt(np.diag(cov))
    outer_vols = np.outer(vols, vols)
    corr = cov / outer_vols
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return corr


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
                "W": 52.0,
                "M": 12.0,
                "ME": 12.0,
                "MS": 12.0,
                "Q": 4.0,
                "QUARTERLY": 4.0,
                "A": 1.0,
                "Y": 1.0,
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
                inf_u = inferred.upper()
                if "Y" in inf_u or "A" in inf_u:
                    return 1.0
                if "Q" in inf_u:
                    return 4.0
                if "M" in inf_u:
                    return float(DataFrequency.MONTHLY.value)
                if "W" in inf_u:
                    return float(DataFrequency.WEEKLY.value)
                if "B" in inf_u or "D" in inf_u:
                    return float(DataFrequency.DAILY.value)

        diffs_ns = np.diff(idx.to_numpy(dtype="datetime64[ns]")).astype(np.int64)
        diffs_days = diffs_ns.astype(np.float64) / 86_400_000_000_000.0
        pos_days = diffs_days[diffs_days > 0.0]
        if len(pos_days) > 0:
            median_days = float(np.median(pos_days))
            if median_days >= 250.0:
                return 1.0
            if median_days >= 60.0:
                return 4.0
            if median_days >= 20.0:
                return float(DataFrequency.MONTHLY.value)
            if median_days >= 5.0:
                return float(DataFrequency.WEEKLY.value)
            return float(DataFrequency.DAILY.value)

    return float(DataFrequency.DAILY.value)
