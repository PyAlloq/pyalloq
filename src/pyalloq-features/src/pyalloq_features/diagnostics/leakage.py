"""Perturbation and truncation causality auditor for pyalloq-features."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData

from pyalloq_features.core.base import BaseFeatureTransformer
from pyalloq_features.core.exceptions import CausalityViolationError
from pyalloq_features.core.pipeline import TemporalFeaturePipeline


@dataclass(frozen=True, slots=True)
class LeakageViolation:
    """Single detected look-ahead leakage discrepancy."""

    feature_key: str
    cutoff_index: int
    cutoff_timestamp: pd.Timestamp
    mode: Literal["truncation", "future_perturbation", "relational_perturbation"]
    max_abs_diff: float


@dataclass(frozen=True, slots=True)
class LeakageAuditReport:
    """Structured audit report produced by :class:`CausalLeakageAuditor`."""

    passed: bool
    checked_keys: tuple[str, ...]
    cutoffs: tuple[int, ...]
    violations: tuple[LeakageViolation, ...]

    def summary(self) -> str:
        if self.passed:
            return (
                f"CausalLeakageAuditor PASSED across {len(self.checked_keys)} features "
                f"and {len(self.cutoffs)} cutoffs."
            )
        lines = [
            f"CausalLeakageAuditor FAILED with {len(self.violations)} violation(s):"
        ]
        for v in self.violations[:10]:
            lines.append(
                f"  - [{v.mode}] key='{v.feature_key}' cutoff={v.cutoff_timestamp} "
                f"(idx={v.cutoff_index}) max_abs_diff={v.max_abs_diff:.3e}"
            )
        return "\n".join(lines)


class CausalLeakageAuditor:
    """Tests transformers and pipelines for look-ahead leakage via truncation & perturbation."""

    @staticmethod
    def _run_target(
        target: BaseFeatureTransformer | TemporalFeaturePipeline,
        data: MarketData,
    ) -> MarketData:
        if isinstance(target, TemporalFeaturePipeline):
            return target.run(data)
        return target.transform(data)

    @staticmethod
    def _resolve_cutoffs(
        n_obs: int,
        cutoffs: Sequence[float | int],
    ) -> list[int]:
        resolved: list[int] = []
        for c in cutoffs:
            if isinstance(c, float) and 0.0 < c < 1.0:
                idx = int(c * n_obs)
            else:
                idx = int(c)
            if 1 <= idx < n_obs - 1:
                resolved.append(idx)
        return sorted(set(resolved))

    @staticmethod
    def _max_frame_diff(
        a_df: pd.DataFrame,
        b_df: pd.DataFrame,
        *,
        rtol: float,
        atol: float,
    ) -> float | None:
        if not a_df.index.equals(b_df.index) or list(a_df.columns) != list(
            b_df.columns
        ):
            b_df = b_df.reindex(index=a_df.index, columns=a_df.columns)
        a_np = a_df.to_numpy(dtype=np.float64)
        b_np = b_df.to_numpy(dtype=np.float64)
        if np.allclose(a_np, b_np, rtol=rtol, atol=atol, equal_nan=True):
            return None
        fin_a = np.isfinite(a_np)
        fin_b = np.isfinite(b_np)
        if not np.array_equal(fin_a, fin_b):
            return float("inf")
        if np.any(fin_a):
            return float(np.max(np.abs(a_np[fin_a] - b_np[fin_a])))
        return float("inf")

    @staticmethod
    def _perturb_after_cutoff(
        data: MarketData,
        cutoff_idx: int,
        rng: np.random.Generator,
    ) -> MarketData:
        pert_prices = data.prices.copy()
        t_tail = len(pert_prices) - (cutoff_idx + 1)
        if t_tail > 0:
            mult = rng.uniform(0.3, 3.0, size=(t_tail, pert_prices.shape[1]))
            pert_prices.iloc[cutoff_idx + 1 :] = (
                pert_prices.iloc[cutoff_idx + 1 :].to_numpy(dtype=np.float64) * mult
            )

        pert_features: dict[str, pd.DataFrame] = {}
        for k, df in data.features.items():
            df_c = df.copy()
            if t_tail > 0:
                noise_m = rng.uniform(0.4, 2.5, size=(t_tail, df_c.shape[1]))
                noise_a = rng.normal(0.0, 5.0, size=(t_tail, df_c.shape[1]))
                df_c.iloc[cutoff_idx + 1 :] = (
                    df_c.iloc[cutoff_idx + 1 :].to_numpy(dtype=np.float64) * noise_m
                    + noise_a
                )
            pert_features[k] = df_c

        return MarketData(
            assets=list(data.assets),
            prices=pert_prices,
            features=pert_features,
            future_features=dict(data.future_features),
            cross_sectional=data.cross_sectional,
            risk_free_rate=data.risk_free_rate,
            risk_aversion=data.risk_aversion,
            feature_metadata=dict(data.feature_metadata),
            relational_features=dict(data.relational_features),
        )

    def audit(
        self,
        target: BaseFeatureTransformer | TemporalFeaturePipeline,
        data: MarketData,
        *,
        cutoffs: Sequence[float | int] = (0.5, 0.75),
        rtol: float = 1e-10,
        atol: float = 1e-10,
        check_truncation: bool = True,
        check_perturbation: bool = True,
        check_relational: bool = True,
        random_state: int = 42,
    ) -> LeakageAuditReport:
        """Audit ``target`` for look-ahead bias across truncation and future perturbations."""
        n_obs = len(data.prices)
        cutoff_indices = self._resolve_cutoffs(n_obs, cutoffs)
        base_out = self._run_target(target, data)

        if isinstance(target, BaseFeatureTransformer) and target.produces:
            keys_to_check = [k for k in target.produces if k in base_out.features]
        else:
            keys_to_check = list(base_out.features.keys())

        rng = np.random.default_rng(random_state)
        violations: list[LeakageViolation] = []

        for c_idx in cutoff_indices:
            c_ts = pd.Timestamp(data.prices.index[c_idx])

            if check_truncation:
                trunc_in = data.slice_time(c_ts)
                trunc_out = self._run_target(target, trunc_in)
                for key in keys_to_check:
                    if key not in trunc_out.features:
                        violations.append(
                            LeakageViolation(
                                feature_key=key,
                                cutoff_index=c_idx,
                                cutoff_timestamp=c_ts,
                                mode="truncation",
                                max_abs_diff=float("inf"),
                            )
                        )
                        continue
                    diff = self._max_frame_diff(
                        base_out.features[key].loc[:c_ts],
                        trunc_out.features[key].loc[:c_ts],
                        rtol=rtol,
                        atol=atol,
                    )
                    if diff is not None:
                        violations.append(
                            LeakageViolation(
                                feature_key=key,
                                cutoff_index=c_idx,
                                cutoff_timestamp=c_ts,
                                mode="truncation",
                                max_abs_diff=diff,
                            )
                        )

            if check_perturbation:
                pert_in = self._perturb_after_cutoff(data, c_idx, rng)
                pert_out = self._run_target(target, pert_in)
                for key in keys_to_check:
                    if key not in pert_out.features:
                        violations.append(
                            LeakageViolation(
                                feature_key=key,
                                cutoff_index=c_idx,
                                cutoff_timestamp=c_ts,
                                mode="future_perturbation",
                                max_abs_diff=float("inf"),
                            )
                        )
                        continue
                    diff = self._max_frame_diff(
                        base_out.features[key].loc[:c_ts],
                        pert_out.features[key].loc[:c_ts],
                        rtol=rtol,
                        atol=atol,
                    )
                    if diff is not None:
                        violations.append(
                            LeakageViolation(
                                feature_key=key,
                                cutoff_index=c_idx,
                                cutoff_timestamp=c_ts,
                                mode="future_perturbation",
                                max_abs_diff=diff,
                            )
                        )

                if check_relational and base_out.relational_features:
                    for rkey, rel_base in base_out.relational_features.items():
                        if rkey not in pert_out.relational_features:
                            violations.append(
                                LeakageViolation(
                                    feature_key=rkey,
                                    cutoff_index=c_idx,
                                    cutoff_timestamp=c_ts,
                                    mode="relational_perturbation",
                                    max_abs_diff=float("inf"),
                                )
                            )
                            continue
                        try:
                            mat_base = rel_base.at(c_ts, mode="asof", as_dense=True)
                        except KeyError:
                            continue
                        try:
                            mat_pert = pert_out.relational_features[rkey].at(
                                c_ts, mode="asof", as_dense=True
                            )
                        except KeyError:
                            violations.append(
                                LeakageViolation(
                                    feature_key=rkey,
                                    cutoff_index=c_idx,
                                    cutoff_timestamp=c_ts,
                                    mode="relational_perturbation",
                                    max_abs_diff=float("inf"),
                                )
                            )
                            continue
                        if not np.allclose(
                            mat_base, mat_pert, rtol=rtol, atol=atol, equal_nan=True
                        ):
                            violations.append(
                                LeakageViolation(
                                    feature_key=rkey,
                                    cutoff_index=c_idx,
                                    cutoff_timestamp=c_ts,
                                    mode="relational_perturbation",
                                    max_abs_diff=float(
                                        np.max(np.abs(mat_base - mat_pert))
                                    ),
                                )
                            )

        return LeakageAuditReport(
            passed=len(violations) == 0,
            checked_keys=tuple(keys_to_check),
            cutoffs=tuple(cutoff_indices),
            violations=tuple(violations),
        )

    def assert_causal(
        self,
        target: BaseFeatureTransformer | TemporalFeaturePipeline,
        data: MarketData,
        *,
        cutoffs: Sequence[float | int] = (0.5, 0.75),
        rtol: float = 1e-10,
        atol: float = 1e-10,
        check_truncation: bool = True,
        check_perturbation: bool = True,
        check_relational: bool = True,
        random_state: int = 42,
    ) -> LeakageAuditReport:
        """Run :meth:`audit` and raise :class:`CausalityViolationError` on any violation."""
        report = self.audit(
            target,
            data,
            cutoffs=cutoffs,
            rtol=rtol,
            atol=atol,
            check_truncation=check_truncation,
            check_perturbation=check_perturbation,
            check_relational=check_relational,
            random_state=random_state,
        )
        if not report.passed:
            raise CausalityViolationError(report.summary())
        return report


__all__ = ["CausalLeakageAuditor", "LeakageAuditReport", "LeakageViolation"]
