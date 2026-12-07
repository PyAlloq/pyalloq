"""Causal feature orthogonalization (Gram-Schmidt, PCA, ZCA whitening)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Literal

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.features import FeatureMeta, FeatureRole, FeatureScope

from pyalloq_features.core.base import BaseFeatureTransformer
from pyalloq_features.core.context import ComputeContext
from pyalloq_features.governance._common import resolve_candidate_keys


class CausalOrthogonalizer(BaseFeatureTransformer):
    """Fold-fitted causal linear orthogonalizer (Gram-Schmidt, PCA, or ZCA).

    Fits the standardization parameters and projection matrix strictly on the
    training window, then applies the frozen linear map bar-by-bar out-of-sample.
    """

    scope = FeatureScope.ASSET
    role = FeatureRole.ALPHA
    requires_fit = True

    def __init__(
        self,
        feature_keys: Sequence[str] | None = None,
        *,
        roles: Sequence[FeatureRole] | None = (FeatureRole.ALPHA,),
        exclude_keys: Sequence[str] = (),
        method: Literal["gram_schmidt", "pca", "zca"] = "gram_schmidt",
        n_components: int | None = None,
        variance_threshold: float | None = None,
        prefix: str = "ortho_",
        drop_originals: bool = True,
        eps: float = 1e-6,
    ) -> None:
        self.feature_keys = tuple(feature_keys) if feature_keys is not None else None
        self.roles = tuple(roles) if roles is not None else None
        self.exclude_keys = tuple(exclude_keys)
        self.method: Literal["gram_schmidt", "pca", "zca"] = method
        self.n_components = int(n_components) if n_components is not None else None
        self.variance_threshold = (
            float(variance_threshold) if variance_threshold is not None else None
        )
        self.prefix = prefix
        self.drop_originals = bool(drop_originals)
        self.eps = max(1e-12, float(eps))

        self.is_fitted = False
        self.input_features_: list[str] = []
        self.output_features_: list[str] = []
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.projection_matrix_: np.ndarray | None = None

    def fit(
        self,
        data: MarketData,
        *,
        context: ComputeContext | None = None,
    ) -> CausalOrthogonalizer:
        inputs = resolve_candidate_keys(
            data, self.feature_keys, self.roles, self.exclude_keys
        )
        self.input_features_ = inputs
        if not inputs:
            self.output_features_ = []
            self.mean_ = np.zeros(0, dtype=np.float64)
            self.std_ = np.ones(0, dtype=np.float64)
            self.projection_matrix_ = np.zeros((0, 0), dtype=np.float64)
            self.is_fitted = True
            return self

        idx = data.prices.index
        assets = list(data.prices.columns)
        d_feat = len(inputs)

        cubes = [
            data.features[k]
            .reindex(index=idx, columns=assets)
            .to_numpy(dtype=np.float64)
            for k in inputs
        ]
        x_3d = np.stack(cubes, axis=-1)  # (T, N, D)
        x_flat = x_3d.reshape(-1, d_feat)
        finite_rows = np.all(np.isfinite(x_flat), axis=1)
        x_clean = x_flat[finite_rows]
        if len(x_clean) < max(4, d_feat + 1):
            x_clean = np.nan_to_num(x_flat, nan=0.0, posinf=0.0, neginf=0.0)

        mean_vec = np.mean(x_clean, axis=0)
        std_vec = np.std(x_clean, axis=0)
        std_vec = np.where(std_vec > self.eps, std_vec, 1.0)
        z = (x_clean - mean_vec) / std_vec
        m_obs = max(1, z.shape[0])

        if self.method == "gram_schmidt":
            if m_obs >= d_feat:
                _, r_mat = np.linalg.qr(z, mode="reduced")
                w_mat = np.linalg.pinv(r_mat) * np.sqrt(float(m_obs))
                # Sign-align diagonal so orthogonalized component preserves primary feature sign
                signs = np.where(np.diag(w_mat) >= 0.0, 1.0, -1.0)
                w_mat = w_mat * signs[None, :]
            else:
                w_mat = np.eye(d_feat, dtype=np.float64)
            out_names = [f"{self.prefix}{k}" for k in inputs]
        elif self.method == "pca":
            cov = (z.T @ z) / float(max(1, m_obs - 1))
            cov = 0.5 * (cov + cov.T)
            evals, evecs = np.linalg.eigh(cov)
            order = np.argsort(evals)[::-1]
            evals = np.clip(evals[order], 0.0, None)
            evecs = evecs[:, order]

            k_comp = d_feat
            if self.n_components is not None:
                k_comp = max(1, min(d_feat, self.n_components))
            elif self.variance_threshold is not None:
                total_var = float(np.sum(evals))
                if total_var > 1e-12:
                    cum = np.cumsum(evals) / total_var
                    hits = np.where(cum >= self.variance_threshold)[0]
                    k_comp = int(hits[0] + 1) if len(hits) > 0 else d_feat
            w_mat = evecs[:, :k_comp]
            out_names = [f"{self.prefix}pc{i}" for i in range(k_comp)]
        elif self.method == "zca":
            cov = (z.T @ z) / float(max(1, m_obs - 1))
            cov = 0.5 * (cov + cov.T)
            evals, evecs = np.linalg.eigh(cov)
            inv_sqrt = 1.0 / np.sqrt(np.clip(evals, 0.0, None) + self.eps)
            w_mat = (evecs * inv_sqrt[None, :]) @ evecs.T
            out_names = [f"{self.prefix}{k}" for k in inputs]
        else:
            raise ValueError(f"Unsupported orthogonalization method '{self.method}'.")

        self.mean_ = mean_vec
        self.std_ = std_vec
        self.projection_matrix_ = w_mat
        self.output_features_ = out_names
        self.is_fitted = True
        return self

    def transform(self, data: MarketData) -> MarketData:
        self._check_is_fitted()
        if not self.input_features_:
            return replace(
                data,
                features=dict(data.features),
                feature_metadata=dict(data.feature_metadata),
            )
        assert (
            self.mean_ is not None
            and self.std_ is not None
            and self.projection_matrix_ is not None
        )

        idx = data.prices.index
        assets = list(data.prices.columns)
        t_len = len(idx)
        n_assets = len(assets)
        d_feat = len(self.input_features_)
        k_out = self.projection_matrix_.shape[1]

        cubes = [
            data.features[k]
            .reindex(index=idx, columns=assets)
            .to_numpy(dtype=np.float64)
            for k in self.input_features_
        ]
        x_3d = np.stack(cubes, axis=-1)  # (T, N, D)
        x_flat = x_3d.reshape(-1, d_feat)
        finite_rows = np.all(np.isfinite(x_flat), axis=1)

        out_flat = np.full((len(x_flat), k_out), np.nan, dtype=np.float64)
        if np.any(finite_rows):
            z_rows = (x_flat[finite_rows] - self.mean_) / self.std_
            out_flat[finite_rows] = z_rows @ self.projection_matrix_
        out_3d = out_flat.reshape(t_len, n_assets, k_out)

        new_features = dict(data.features)
        new_meta = dict(data.feature_metadata)
        if self.drop_originals:
            for orig in self.input_features_:
                new_features.pop(orig, None)
                new_meta.pop(orig, None)

        deps = tuple(self.input_features_)
        for j, out_name in enumerate(self.output_features_):
            new_features[out_name] = pd.DataFrame(
                out_3d[:, :, j], index=idx, columns=assets, dtype=np.float64
            )
            new_meta[out_name] = FeatureMeta(
                name=out_name,
                scope=FeatureScope.ASSET,
                role=self.role,
                source=self.source,
                frequency=self.frequency,
                is_causal=True,
                requires_fit=True,
                dependencies=deps,
            )

        return replace(data, features=new_features, feature_metadata=new_meta)


__all__ = ["CausalOrthogonalizer"]
