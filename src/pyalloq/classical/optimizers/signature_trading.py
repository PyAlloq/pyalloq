"""Convex Signature Trading allocator (Futter, Horvath & Wiese, 2023)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar, Literal

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.interfaces import BaseAllocator
from pyalloq_core.results import OptimizationResult

from pyalloq.classical.optimizers._constraints import project_weights_onto_constraints

SignatureMode = Literal["per_asset", "factor", "joint"]


def signature_dimension(n_channels: int, depth: Literal[2, 3] = 2) -> int:
    """Exact dimension of the truncated tensor-algebra signature up to ``depth``."""
    d = max(1, int(n_channels))
    dim = 1 + d + d * d
    if depth == 3:
        dim += d * d * d
    return dim


def augment_lead_lag(series: np.ndarray) -> np.ndarray:
    """Hoff lead-lag transform mapping a ``(W, C)`` path to ``(2W - 1, 2C)``."""
    arr = np.asarray(series, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    w_len, c_dim = arr.shape
    if w_len < 2:
        return np.concatenate([arr, arr], axis=1)
    out = np.empty((2 * w_len - 1, 2 * c_dim), dtype=np.float64)
    out[0, :c_dim] = arr[0]
    out[0, c_dim:] = arr[0]
    for k in range(w_len - 1):
        out[2 * k + 1, :c_dim] = arr[k + 1]
        out[2 * k + 1, c_dim:] = arr[k]
        out[2 * k + 2, :c_dim] = arr[k + 1]
        out[2 * k + 2, c_dim:] = arr[k + 1]
    return out


def compute_truncated_signature(
    path: np.ndarray,
    depth: Literal[2, 3] = 2,
) -> np.ndarray:
    """Compute exact piecewise-linear truncated path signature up to level 2 or 3.

    Returns ``[1, S^1, vec(S^2)]`` (plus ``vec(S^3)`` when ``depth == 3``).
    """
    arr = np.asarray(path, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("`path` must be 2D of shape (W, D).")
    w_len, d_dim = arr.shape
    if w_len < 2:
        out = np.zeros(signature_dimension(d_dim, depth), dtype=np.float64)
        out[0] = 1.0
        return out

    rel = arr - arr[0:1, :]
    dx = np.diff(rel, axis=0)  # (W - 1, D)
    x_mid = 0.5 * (rel[:-1, :] + rel[1:, :])  # (W - 1, D)

    s1 = rel[-1, :]  # (D,)
    s2 = x_mid.T @ dx  # (D, D) exact piecewise-linear Chen integral

    parts: list[np.ndarray] = [np.array([1.0], dtype=np.float64), s1, s2.ravel()]

    if depth == 3:
        # Running level-2 signature along segments: S^2_mid = S^2_prev + 0.5 * (X_mid outer dx) + ...
        # Exact piecewise-linear Chen step for level 3:
        # S^3_{t+1}^{ijk} += S^2_t^{ij} dx^k + 0.5 * X_t^i dx^j dx^k + (1/6) dx^i dx^j dx^k
        s2_running = np.zeros((d_dim, d_dim), dtype=np.float64)
        s3 = np.zeros((d_dim, d_dim, d_dim), dtype=np.float64)
        for t in range(dx.shape[0]):
            dx_t = dx[t]
            x_t = rel[t]
            dx_outer = np.outer(dx_t, dx_t)
            s3 += np.einsum("ij,k->ijk", s2_running, dx_t)
            s3 += 0.5 * np.einsum("i,jk->ijk", x_t, dx_outer)
            s3 += (1.0 / 6.0) * np.einsum("i,jk->ijk", dx_t, dx_outer)
            s2_running += np.outer(x_t, dx_t) + 0.5 * dx_outer
        parts.append(s3.ravel())

    return np.concatenate(parts)


class SignaturePortfolioAllocator(BaseAllocator):
    """Convex Signature Trading allocator (Futter, Horvath & Wiese, 2023).

    Parameterizes path-dependent portfolio weights as linear functionals of
    truncated path signatures ``w_{i, t} = <ell_i, S^{<=M}(X)_{t-W, t}>`` and
    solves the closed-form ridge-regularized mean-variance QP directly in
    signature-PnL space without deep-learning training instability.

    Supports three scaling modes:
    - ``"per_asset"`` (default): builds per-asset ``(time, log_price, market_idx)``
      paths (with optional Hoff lead-lag), scaling linearly in ``N``.
    - ``"factor"``: builds causal in-window PCA factor trajectories shared across assets.
    - ``"joint"``: full multi-asset signature path guarded by ``max_signature_dim``.
    """

    requires_cov: ClassVar[bool] = False
    requires_returns: ClassVar[bool] = False

    def __init__(
        self,
        tickers: list[str] | None = None,
        *,
        mode: SignatureMode = "per_asset",
        depth: Literal[2, 3] = 2,
        window: int = 20,
        lookback: int | None = 126,
        lead_lag: bool = True,
        n_factors: int = 3,
        max_signature_dim: int = 512,
        risk_aversion: float = 1.0,
        ridge_alpha: float = 1e-2,
        weight_bounds: tuple[float, float] | Mapping[str, tuple[float, float]] = (
            0.0,
            1.0,
        ),
        market_neutral: bool = False,
        fully_invested: bool = True,
        max_leverage: float | None = None,
        max_turnover: float | None = None,
        sector_mapper: Mapping[str, str] | pd.Series | None = None,
        sector_lower: Mapping[str, float] | None = None,
        sector_upper: Mapping[str, float] | None = None,
    ) -> None:
        if mode not in ("per_asset", "factor", "joint"):
            raise ValueError("`mode` must be 'per_asset', 'factor', or 'joint'.")
        if depth not in (2, 3):
            raise ValueError("`depth` must be 2 or 3.")
        if window < 4:
            raise ValueError("`window` must be >= 4.")
        if lookback is not None and int(lookback) <= window + 2:
            raise ValueError("`lookback` must exceed `window + 2`.")
        if max_signature_dim < 16:
            raise ValueError("`max_signature_dim` must be >= 16.")
        if risk_aversion <= 0.0 or ridge_alpha <= 0.0:
            raise ValueError("`risk_aversion` and `ridge_alpha` must be > 0.")

        super().__init__(tickers or [])
        self.mode: SignatureMode = mode
        self.depth: Literal[2, 3] = depth
        self.window = int(window)
        self.lookback = int(lookback) if lookback is not None else None
        self.lead_lag = bool(lead_lag)
        self.n_factors = max(1, int(n_factors))
        self.max_signature_dim = int(max_signature_dim)
        self.risk_aversion = float(risk_aversion)
        self.ridge_alpha = float(ridge_alpha)
        self.weight_bounds = weight_bounds
        self.market_neutral = bool(market_neutral)
        self.fully_invested = bool(fully_invested)
        self.max_leverage = max_leverage
        self.max_turnover = max_turnover
        self.sector_mapper = sector_mapper
        self.sector_lower = sector_lower
        self.sector_upper = sector_upper

    def _per_decision_channel_count(self, n_assets: int) -> int:
        if self.mode == "per_asset":
            return 4 if self.lead_lag else 3
        if self.mode == "factor":
            k_f = min(self.n_factors, n_assets)
            return 1 + k_f
        return 1 + (2 * n_assets if self.lead_lag else n_assets)

    def _extract_asset_signatures(
        self,
        log_prices: np.ndarray,
        rets: np.ndarray,
    ) -> np.ndarray:
        """Compute causal rolling signatures ``phi`` of shape ``(n_steps, N, K)``."""
        t_len, n_assets = log_prices.shape
        w_len = self.window
        n_steps = t_len - w_len + 1
        t_grid = np.linspace(0.0, 1.0, w_len, dtype=np.float64)[:, None]

        if self.mode == "per_asset":
            mkt_log = np.mean(log_prices, axis=1, keepdims=True)
            k_dim = signature_dimension(4 if self.lead_lag else 3, self.depth)
            phi = np.empty((n_steps, n_assets, k_dim), dtype=np.float64)
            for s_idx in range(n_steps):
                t0 = s_idx
                t1 = s_idx + w_len
                mkt_seg = mkt_log[t0:t1]
                for i in range(n_assets):
                    lp_seg = log_prices[t0:t1, i : i + 1]
                    if self.lead_lag:
                        ll = augment_lead_lag(lp_seg)
                        t_ll = np.linspace(0.0, 1.0, ll.shape[0], dtype=np.float64)[
                            :, None
                        ]
                        mkt_ll = np.interp(
                            np.linspace(0.0, 1.0, ll.shape[0]),
                            np.linspace(0.0, 1.0, w_len),
                            mkt_seg[:, 0],
                        )[:, None]
                        path = np.concatenate([t_ll, ll, mkt_ll], axis=1)
                    else:
                        path = np.concatenate([t_grid, lp_seg, mkt_seg], axis=1)
                    phi[s_idx, i] = compute_truncated_signature(path, depth=self.depth)
            return phi

        if self.mode == "factor":
            k_f = min(self.n_factors, n_assets)
            # Causal PCA over training returns strictly up to T - 1
            train_r = rets[:-1] if len(rets) > 1 else rets
            r_centered = train_r - np.mean(train_r, axis=0, keepdims=True)
            cov_r = (r_centered.T @ r_centered) / max(1, len(r_centered) - 1)
            eigvals, eigvecs = np.linalg.eigh(0.5 * (cov_r + cov_r.T))
            top_vecs = eigvecs[:, np.argsort(-eigvals)[:k_f]]  # (N, k_f)
            factor_paths = log_prices @ top_vecs  # (T, k_f)
            k_dim = signature_dimension(1 + k_f, self.depth)
            phi = np.empty((n_steps, n_assets, k_dim), dtype=np.float64)
            for s_idx in range(n_steps):
                path = np.concatenate(
                    [t_grid, factor_paths[s_idx : s_idx + w_len]], axis=1
                )
                sig_vec = compute_truncated_signature(path, depth=self.depth)
                phi[s_idx, :, :] = sig_vec[None, :]
            return phi

        # Joint multi-asset mode
        d_ch = self._per_decision_channel_count(n_assets)
        k_dim = signature_dimension(d_ch, self.depth)
        phi = np.empty((n_steps, n_assets, k_dim), dtype=np.float64)
        for s_idx in range(n_steps):
            lp_seg = log_prices[s_idx : s_idx + w_len]
            if self.lead_lag:
                ll = augment_lead_lag(lp_seg)
                t_ll = np.linspace(0.0, 1.0, ll.shape[0], dtype=np.float64)[:, None]
                path = np.concatenate([t_ll, ll], axis=1)
            else:
                path = np.concatenate([t_grid, lp_seg], axis=1)
            sig_vec = compute_truncated_signature(path, depth=self.depth)
            phi[s_idx, :, :] = sig_vec[None, :]
        return phi

    def allocate(
        self,
        data: MarketData,
        cov_matrix: pd.DataFrame | None = None,
        expected_returns: pd.Series | None = None,
        **kwargs: Any,
    ) -> OptimizationResult:
        assets = list(data.prices.columns)
        n_assets = len(assets)
        current_weights: pd.Series | None = kwargs.get("current_weights")

        d_ch = self._per_decision_channel_count(n_assets)
        sig_dim = signature_dimension(d_ch, self.depth)
        if sig_dim > self.max_signature_dim:
            raise ValueError(
                f"Signature dimension {sig_dim} (mode={self.mode!r}, depth={self.depth}, "
                f"channels={d_ch}) exceeds max_signature_dim={self.max_signature_dim}. "
                "Use mode='per_asset' or 'factor', depth=2, or raise max_signature_dim."
            )

        prices_df = data.prices.iloc[-self.lookback :] if self.lookback else data.prices
        prices_df = prices_df.ffill().bfill()
        t_len = len(prices_df)
        if t_len <= self.window + 2:
            raw_w = np.full(n_assets, 1.0 / max(1, n_assets), dtype=np.float64)
            return OptimizationResult(
                name="SignaturePortfolio",
                weights=pd.Series(raw_w, index=assets),
                status="FALLBACK_EQUAL_WEIGHT",
                metadata={
                    "mode": self.mode,
                    "depth": self.depth,
                    "sig_dim_per_asset": sig_dim,
                },
            )

        prices_arr = np.clip(prices_df.to_numpy(dtype=np.float64), 1e-8, None)
        log_prices = np.log(prices_arr)
        rets = np.vstack(
            [
                np.zeros((1, n_assets), dtype=np.float64),
                prices_arr[1:] / prices_arr[:-1] - 1.0,
            ]
        )

        # phi shape: (n_steps, N, K) where phi[s] uses prices[s : s + window]
        # Next-step return after phi[s] is rets[s + window]
        phi = self._extract_asset_signatures(log_prices, rets)
        n_train = phi.shape[0] - 1
        phi_train = phi[:n_train]  # (n_train, N, K)
        phi_latest = phi[-1]  # (N, K)
        r_next = rets[self.window : self.window + n_train]  # (n_train, N)

        # Standardize non-constant signature channels strictly from training slice
        if sig_dim > 1:
            mean_s = np.mean(phi_train[:, :, 1:], axis=0, keepdims=True)
            std_s = np.std(phi_train[:, :, 1:], axis=0, keepdims=True) + 1e-8
            phi_train_norm = phi_train.copy()
            phi_latest_norm = phi_latest.copy()
            phi_train_norm[:, :, 1:] = np.clip(
                (phi_train[:, :, 1:] - mean_s) / std_s, -5.0, 5.0
            )
            phi_latest_norm[:, 1:] = np.clip(
                (phi_latest[:, 1:] - mean_s[0]) / std_s[0], -5.0, 5.0
            )
        else:
            phi_train_norm = phi_train
            phi_latest_norm = phi_latest

        # Z[t, i, k] = phi_train_norm[t, i, k] * r_next[t, i]
        z_tensor = phi_train_norm * r_next[:, :, None]
        raw_w = np.zeros(n_assets, dtype=np.float64)
        in_sample_pnl = np.zeros(n_train, dtype=np.float64)

        if n_assets * sig_dim <= self.max_signature_dim:
            z_flat = z_tensor.reshape(n_train, n_assets * sig_dim)
            mu_sig = np.mean(z_flat, axis=0)
            centered = z_flat - mu_sig[None, :]
            cov_sig = (centered.T @ centered) / max(1, n_train - 1)
            cov_reg = cov_sig + self.ridge_alpha * np.eye(
                n_assets * sig_dim, dtype=np.float64
            )
            ell_flat = np.linalg.solve(cov_reg, mu_sig) / self.risk_aversion
            ell_mat = ell_flat.reshape(n_assets, sig_dim)
            raw_w = np.sum(ell_mat * phi_latest_norm, axis=1)
            in_sample_pnl = z_flat @ ell_flat
        else:
            # Scalable block-diagonal per-asset signature ridge solve
            for i in range(n_assets):
                z_i = z_tensor[:, i, :]
                mu_i = np.mean(z_i, axis=0)
                c_i = z_i - mu_i[None, :]
                cov_i = (c_i.T @ c_i) / max(1, n_train - 1)
                cov_reg = cov_i + self.ridge_alpha * np.eye(sig_dim, dtype=np.float64)
                ell_i = np.linalg.solve(cov_reg, mu_i) / self.risk_aversion
                raw_w[i] = float(np.dot(ell_i, phi_latest_norm[i]))
                in_sample_pnl += z_i @ ell_i

        pnl_std = float(np.std(in_sample_pnl, ddof=1)) if n_train > 1 else 0.0
        sig_sharpe = (
            float(np.mean(in_sample_pnl) / pnl_std * np.sqrt(252.0))
            if pnl_std > 1e-12
            else 0.0
        )

        proj_w, proj_status = project_weights_onto_constraints(
            raw_w,
            assets,
            data,
            weight_bounds=self.weight_bounds,
            market_neutral=self.market_neutral,
            fully_invested=self.fully_invested,
            max_leverage=self.max_leverage,
            max_turnover=self.max_turnover,
            current_weights=current_weights,
            sector_mapper=self.sector_mapper,
            sector_lower=self.sector_lower,
            sector_upper=self.sector_upper,
        )

        return OptimizationResult(
            name="SignaturePortfolio",
            weights=pd.Series(proj_w, index=assets),
            status=proj_status or "OPTIMAL_SIGNATURE_TRADING",
            metadata={
                "mode": self.mode,
                "depth": self.depth,
                "sig_dim_per_asset": sig_dim,
                "n_training_steps": n_train,
                "in_sample_sig_sharpe": sig_sharpe,
            },
        )


__all__ = [
    "SignatureMode",
    "SignaturePortfolioAllocator",
    "augment_lead_lag",
    "compute_truncated_signature",
    "signature_dimension",
]
