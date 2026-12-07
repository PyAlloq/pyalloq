"""Graph centrality, precision-graph Laplacian, and Diebold-Yilmaz spillover features."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.features import (
    FeatureMeta,
    FeatureRole,
    FeatureScope,
    RelationalTensor,
)

from pyalloq_features.core.base import BaseFeatureTransformer
from pyalloq_features.core.context import ComputeContext


def _precision_graph_and_laplacian(
    corr: np.ndarray,
    precision_ridge: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Build non-negative partial correlation adjacency W, normalized Laplacian L, centrality, degree, Fiedler."""
    n = corr.shape[0]
    if n <= 1:
        return (
            np.zeros((n, n), dtype=np.float64),
            np.zeros((n, n), dtype=np.float64),
            np.ones(n, dtype=np.float64),
            np.zeros(n, dtype=np.float64),
            0.0,
        )

    reg_corr = corr + float(precision_ridge) * np.eye(n, dtype=np.float64)
    theta = np.linalg.pinv(reg_corr)
    diag = np.sqrt(np.clip(np.diag(theta), 1e-12, None))
    pcorr = -theta / np.outer(diag, diag)
    np.fill_diagonal(pcorr, 0.0)
    adj = np.clip(pcorr, 0.0, 1.0)
    adj = 0.5 * (adj + adj.T)

    deg_raw = np.sum(adj, axis=1)
    degree_norm = deg_raw / float(max(1, n - 1))

    # Normalized Laplacian L = I - D^{-1/2} W D^{-1/2} (zero row/col for isolated nodes)
    inv_sqrt_d = np.where(
        deg_raw > 1e-12, 1.0 / np.sqrt(np.clip(deg_raw, 1e-12, None)), 0.0
    )
    norm_adj = adj * np.outer(inv_sqrt_d, inv_sqrt_d)
    lap = np.diag((deg_raw > 1e-12).astype(np.float64)) - norm_adj
    lap = 0.5 * (lap + lap.T)

    lap_evals = np.linalg.eigvalsh(lap)
    fiedler = float(max(0.0, lap_evals[1])) if n >= 2 else 0.0

    # Eigenvector centrality from principal eigenvector of symmetric W
    w_evals, w_evecs = np.linalg.eigh(adj)
    if float(np.max(w_evals)) > 1e-12:
        cent = np.abs(w_evecs[:, -1])
        cent_sum = float(np.sum(cent))
        centrality = cent / cent_sum if cent_sum > 1e-12 else np.full(n, 1.0 / n)
    else:
        centrality = np.full(n, 1.0 / n, dtype=np.float64)

    return adj, lap, centrality, degree_norm, fiedler


def _diebold_yilmaz_fevd(
    ret_window: np.ndarray,
    horizon: int = 5,
    var_ridge: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute Diebold-Yilmaz (2012) Generalized FEVD matrix, net spillover, and TSI."""
    t_obs, n = ret_window.shape
    if n <= 1 or t_obs < 6:
        eye = np.eye(n, dtype=np.float64)
        return eye, np.zeros(n, dtype=np.float64), 0.0

    valid_rows = np.all(np.isfinite(ret_window), axis=1)
    clean = ret_window[valid_rows]
    if clean.shape[0] < 6:
        eye = np.eye(n, dtype=np.float64)
        return eye, np.zeros(n, dtype=np.float64), 0.0

    # Standardize returns per column inside window for numerical conditioning
    sd = np.std(clean, axis=0, ddof=1)
    sd = np.where(sd > 1e-10, sd, 1.0)
    z = (clean - np.mean(clean, axis=0)) / sd

    x_lag = z[:-1]
    y_cur = z[1:]
    t_eff = x_lag.shape[0]

    xtx = x_lag.T @ x_lag + float(var_ridge) * float(t_eff) * np.eye(
        n, dtype=np.float64
    )
    b_coef = np.linalg.pinv(xtx) @ (x_lag.T @ y_cur)
    a_mat = b_coef.T

    # Dampen unstable VAR(1) companion matrix
    eigvals = np.linalg.eigvals(a_mat)
    rho = float(np.max(np.abs(eigvals))) if len(eigvals) > 0 else 0.0
    if rho > 0.98:
        a_mat = a_mat * (0.98 / rho)

    resid = y_cur - x_lag @ a_mat.T
    sigma_u = (resid.T @ resid) / float(max(1, t_eff)) + 1e-8 * np.eye(
        n, dtype=np.float64
    )
    sigma_diag = np.clip(np.diag(sigma_u), 1e-10, None)

    num = np.zeros((n, n), dtype=np.float64)
    den = np.zeros(n, dtype=np.float64)
    phi_h = np.eye(n, dtype=np.float64)
    for _ in range(max(1, horizon)):
        phi_sig = phi_h @ sigma_u
        num += (phi_sig**2) / sigma_diag[None, :]
        den += np.diag(phi_sig @ phi_h.T)
        phi_h = phi_h @ a_mat

    theta = num / np.clip(den[:, None], 1e-12, None)
    row_sums = np.clip(np.sum(theta, axis=1, keepdims=True), 1e-12, None)
    theta_tilde = theta / row_sums

    off_diag_sum = float(np.sum(theta_tilde) - np.trace(theta_tilde))
    tsi = float(np.clip(off_diag_sum / float(n), 0.0, 1.0))

    # To others j (col j off-diag) minus From others j (row j off-diag)
    to_others = (np.sum(theta_tilde, axis=0) - np.diag(theta_tilde)) / float(n)
    from_others = (np.sum(theta_tilde, axis=1) - np.diag(theta_tilde)) / float(n)
    net_spillover = to_others - from_others
    return theta_tilde, net_spillover, tsi


class GraphCentralitySpilloverTransformer(BaseFeatureTransformer):
    """Dynamic precision-graph centrality, Laplacian, and Diebold-Yilmaz spillover features.

    Emits all three scopes:
    - ``RELATIONAL`` (``RelationalTensor``): ``precision_adjacency``, ``graph_laplacian``,
      ``dy_spillover_matrix``
    - ``ASSET``: ``graph_eigenvector_centrality``, ``graph_node_degree``, ``dy_net_spillover``
    - ``MACRO``: ``graph_systemic_metrics`` (``total_spillover_index``, ``fiedler_value``)
    """

    scope = FeatureScope.ASSET
    role = FeatureRole.REGIME
    requires_fit = False

    def __init__(
        self,
        window: int = 60,
        *,
        update_every: int = 5,
        var_ridge: float = 1e-2,
        fevd_horizon: int = 5,
        precision_ridge: float = 1e-4,
        prefix: str = "",
    ) -> None:
        self.window = max(8, int(window))
        self.update_every = max(1, int(update_every))
        self.var_ridge = max(1e-6, float(var_ridge))
        self.fevd_horizon = max(1, int(fevd_horizon))
        self.precision_ridge = max(1e-6, float(precision_ridge))
        self.prefix = prefix

        self.requires = ()
        self.produces = (
            f"{self.prefix}graph_eigenvector_centrality",
            f"{self.prefix}graph_node_degree",
            f"{self.prefix}dy_net_spillover",
            f"{self.prefix}graph_systemic_metrics",
        )

    def transform(self, data: MarketData) -> MarketData:
        return self.transform_with_context(data, None)

    def transform_with_context(
        self,
        data: MarketData,
        context: ComputeContext | None = None,
    ) -> MarketData:
        ctx = context if context is not None else ComputeContext()
        corr_map = ctx.rolling_shrunk_corr(
            data, window=self.window, step=self.update_every
        )
        rets_df = ctx.simple_returns(data)
        rets_np = rets_df.to_numpy(dtype=np.float64)
        idx = data.prices.index
        assets = list(data.prices.columns)
        t_len = len(idx)
        n_assets = len(assets)
        ts_to_pos = {pd.Timestamp(ts): pos for pos, ts in enumerate(idx)}

        cent_df = pd.DataFrame(np.nan, index=idx, columns=assets, dtype=np.float64)
        deg_df = pd.DataFrame(np.nan, index=idx, columns=assets, dtype=np.float64)
        net_df = pd.DataFrame(np.nan, index=idx, columns=assets, dtype=np.float64)
        macro_df = pd.DataFrame(
            np.nan,
            index=idx,
            columns=["total_spillover_index", "fiedler_value"],
            dtype=np.float64,
        )

        adj_snaps: dict[pd.Timestamp | str, np.ndarray] = {}
        lap_snaps: dict[pd.Timestamp | str, np.ndarray] = {}
        dy_snaps: dict[pd.Timestamp | str, np.ndarray] = {}

        if t_len >= self.window and n_assets > 0:
            for ts, corr in corr_map.items():
                pos = ts_to_pos.get(ts)
                if pos is None:
                    continue
                adj, lap, cent, deg, fiedler = _precision_graph_and_laplacian(
                    corr, precision_ridge=self.precision_ridge
                )
                win_ret = rets_np[max(0, pos - self.window + 1) : pos + 1]
                dy_mat, net_sp, tsi = _diebold_yilmaz_fevd(
                    win_ret, horizon=self.fevd_horizon, var_ridge=self.var_ridge
                )

                adj_snaps[ts] = adj
                lap_snaps[ts] = lap
                dy_snaps[ts] = dy_mat

                cent_df.iloc[pos] = cent
                deg_df.iloc[pos] = deg
                net_df.iloc[pos] = net_sp
                macro_df.iloc[pos] = [tsi, fiedler]

        k_cent = f"{self.prefix}graph_eigenvector_centrality"
        k_deg = f"{self.prefix}graph_node_degree"
        k_net = f"{self.prefix}dy_net_spillover"
        k_sys = f"{self.prefix}graph_systemic_metrics"

        k_adj = f"{self.prefix}precision_adjacency"
        k_lap = f"{self.prefix}graph_laplacian"
        k_dy = f"{self.prefix}dy_spillover_matrix"

        out_features = {
            k_cent: cent_df.ffill(),
            k_deg: deg_df.ffill(),
            k_net: net_df.ffill(),
            k_sys: macro_df.ffill(),
        }
        out_relational = {
            k_adj: RelationalTensor(
                adj_snaps, assets=assets, name=k_adj, directed=False
            ),
            k_lap: RelationalTensor(
                lap_snaps, assets=assets, name=k_lap, directed=False
            ),
            k_dy: RelationalTensor(dy_snaps, assets=assets, name=k_dy, directed=True),
        }
        out_meta = {
            k_cent: FeatureMeta(
                name=k_cent, scope=FeatureScope.ASSET, role=FeatureRole.REGIME
            ),
            k_deg: FeatureMeta(
                name=k_deg, scope=FeatureScope.ASSET, role=FeatureRole.REGIME
            ),
            k_net: FeatureMeta(
                name=k_net, scope=FeatureScope.ASSET, role=FeatureRole.ALPHA
            ),
            k_sys: FeatureMeta(
                name=k_sys, scope=FeatureScope.MACRO, role=FeatureRole.REGIME
            ),
            k_adj: FeatureMeta(
                name=k_adj, scope=FeatureScope.RELATIONAL, role=FeatureRole.RELATIONAL
            ),
            k_lap: FeatureMeta(
                name=k_lap, scope=FeatureScope.RELATIONAL, role=FeatureRole.RELATIONAL
            ),
            k_dy: FeatureMeta(
                name=k_dy, scope=FeatureScope.RELATIONAL, role=FeatureRole.RELATIONAL
            ),
        }

        return self._attach(
            data,
            features=out_features,
            relational_features=out_relational,
            metadata=out_meta,
        )


__all__ = ["GraphCentralitySpilloverTransformer"]
