"""Feature quality diagnostics: IC/IC-IR, autocorrelation, turnover, staleness, and VIF."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureScope

from pyalloq_features.governance._common import (
    compute_purged_forward_returns,
    spearman_cs_ic,
)


@dataclass(frozen=True, slots=True)
class FeatureQualityRecord:
    """Diagnostic summary for a single feature in ``MarketData.features``."""

    name: str
    scope: str
    role: str
    nan_fraction: float
    coverage: float
    mean_ic: float | None
    ic_std: float | None
    ic_ir: float | None
    autocorr_lag1: float | None
    turnover_proxy: float | None
    median_age_days: float | None
    p95_age_days: float | None
    max_abs_corr: float | None
    vif: float | None


@dataclass(frozen=True, slots=True)
class FeatureDiagnosticsReport:
    """Structured quality report across all features in ``MarketData``."""

    records: tuple[FeatureQualityRecord, ...]

    def to_dataframe(self) -> pd.DataFrame:
        if not self.records:
            return pd.DataFrame(
                columns=[
                    "name",
                    "scope",
                    "role",
                    "nan_fraction",
                    "coverage",
                    "mean_ic",
                    "ic_std",
                    "ic_ir",
                    "autocorr_lag1",
                    "turnover_proxy",
                    "median_age_days",
                    "p95_age_days",
                    "max_abs_corr",
                    "vif",
                ]
            )
        return pd.DataFrame([asdict(r) for r in self.records])

    def flagged_features(
        self,
        *,
        max_nan: float = 0.30,
        min_abs_ic: float | None = None,
        max_vif: float | None = 10.0,
        max_p95_age_days: float | None = None,
    ) -> list[str]:
        flagged: list[str] = []
        for rec in self.records:
            if rec.nan_fraction > max_nan:
                flagged.append(rec.name)
                continue
            if (
                min_abs_ic is not None
                and rec.mean_ic is not None
                and abs(rec.mean_ic) < min_abs_ic
            ):
                flagged.append(rec.name)
                continue
            if max_vif is not None and rec.vif is not None and rec.vif > max_vif:
                flagged.append(rec.name)
                continue
            if (
                max_p95_age_days is not None
                and rec.p95_age_days is not None
                and rec.p95_age_days > max_p95_age_days
            ):
                flagged.append(rec.name)
                continue
        return flagged


class FeatureDiagnostics:
    """Computes predictive, stability, staleness, and collinearity diagnostics."""

    @staticmethod
    def _autocorr_and_turnover(df: pd.DataFrame) -> tuple[float | None, float | None]:
        arr = df.to_numpy(dtype=np.float64)
        if arr.shape[0] < 3 or arr.shape[1] == 0:
            return None, None

        ac_vals: list[float] = []
        to_vals: list[float] = []
        for j in range(arr.shape[1]):
            col = arr[:, j]
            m = np.isfinite(col[:-1]) & np.isfinite(col[1:])
            if int(np.sum(m)) < 3:
                continue
            x0 = col[:-1][m]
            x1 = col[1:][m]
            sd0 = float(np.std(x0))
            sd1 = float(np.std(x1))
            if sd0 > 1e-12 and sd1 > 1e-12:
                ac = float(np.corrcoef(x0, x1)[0, 1])
                if np.isfinite(ac):
                    ac_vals.append(ac)
            sd_all = float(np.std(col[np.isfinite(col)]))
            to_vals.append(float(np.mean(np.abs(x1 - x0)) / (sd_all + 1e-8)))

        mean_ac = float(np.mean(ac_vals)) if ac_vals else None
        mean_to = float(np.mean(to_vals)) if to_vals else None
        return mean_ac, mean_to

    def evaluate(
        self,
        data: MarketData,
        *,
        horizon: int = 5,
        compute_vif: bool = True,
    ) -> FeatureDiagnosticsReport:
        if not data.features:
            return FeatureDiagnosticsReport(records=())

        fwd_ret, valid_len = compute_purged_forward_returns(
            data.prices, horizon=horizon
        )
        assets = list(data.prices.columns)
        idx = data.prices.index

        # Precompute ASSET-feature correlation & VIF matrix
        asset_keys = [
            k
            for k in data.features
            if data.infer_feature_scope(k) == FeatureScope.ASSET
        ]
        max_corr_map: dict[str, float] = {}
        vif_map: dict[str, float] = {}

        if compute_vif and len(asset_keys) >= 2:
            z_cols: list[np.ndarray] = []
            valid_asset_keys: list[str] = []
            for k in asset_keys:
                vec = (
                    data.features[k]
                    .reindex(index=idx, columns=assets)
                    .to_numpy(dtype=np.float64)
                    .reshape(-1)
                )
                fin = np.isfinite(vec)
                if not np.any(fin):
                    continue
                filled = np.where(fin, vec, float(np.mean(vec[fin])))
                sd = float(np.std(filled))
                if sd <= 1e-12:
                    continue
                z_cols.append((filled - float(np.mean(filled))) / sd)
                valid_asset_keys.append(k)

            if len(valid_asset_keys) >= 2:
                z_mat = np.column_stack(z_cols)
                corr_mat = (z_mat.T @ z_mat) / float(max(1, z_mat.shape[0]))
                corr_mat = 0.5 * (corr_mat + corr_mat.T)
                np.fill_diagonal(corr_mat, 1.0)
                abs_off = np.abs(corr_mat.copy())
                np.fill_diagonal(abs_off, 0.0)
                inv_corr = np.linalg.pinv(
                    corr_mat + 1e-8 * np.eye(len(valid_asset_keys), dtype=np.float64)
                )
                vifs = np.diag(inv_corr)
                for i, k in enumerate(valid_asset_keys):
                    max_corr_map[k] = float(np.max(abs_off[i]))
                    vif_map[k] = float(max(1.0, vifs[i]))

        records: list[FeatureQualityRecord] = []
        for k, df in data.features.items():
            scope = data.infer_feature_scope(k)
            meta = data.feature_metadata.get(k)
            role_str = meta.role.value if meta is not None else "unknown"

            arr = df.to_numpy(dtype=np.float64)
            nan_frac = float(np.mean(~np.isfinite(arr))) if arr.size > 0 else 1.0
            coverage = 1.0 - nan_frac

            if scope == FeatureScope.ASSET and valid_len >= 3:
                m_ic, s_ic, ir = spearman_cs_ic(df.iloc[:valid_len], fwd_ret)
            else:
                m_ic, s_ic, ir = None, None, None

            ac1, turn = self._autocorr_and_turnover(df)

            med_age: float | None = None
            p95_age: float | None = None
            if (
                meta is not None
                and meta.staleness_key
                and meta.staleness_key in data.features
            ):
                age_arr = data.features[meta.staleness_key].to_numpy(dtype=np.float64)
                age_fin = age_arr[np.isfinite(age_arr)]
                if len(age_fin) > 0:
                    med_age = float(np.median(age_fin))
                    p95_age = float(np.percentile(age_fin, 95.0))

            records.append(
                FeatureQualityRecord(
                    name=k,
                    scope=scope.value,
                    role=role_str,
                    nan_fraction=nan_frac,
                    coverage=coverage,
                    mean_ic=m_ic,
                    ic_std=s_ic,
                    ic_ir=ir,
                    autocorr_lag1=ac1,
                    turnover_proxy=turn,
                    median_age_days=med_age,
                    p95_age_days=p95_age,
                    max_abs_corr=max_corr_map.get(k),
                    vif=vif_map.get(k),
                )
            )

        return FeatureDiagnosticsReport(records=tuple(records))


__all__ = [
    "FeatureDiagnostics",
    "FeatureDiagnosticsReport",
    "FeatureQualityRecord",
]
