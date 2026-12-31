from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .enums import CovariateKey, CovariateMode
from .features import (
    FeatureMeta,
    FeatureScope,
    RelationalTensor,
    _align_timestamp_to_index,
)
from .utils import compute_clean_returns


@dataclass(kw_only=True)
class MarketData:
    """
    Standardized Parameter Object for all financial data.
    Serves as a single source of truth across the pyalloq SDK
    """

    assets: list[str] = field(default_factory=list)
    prices: pd.DataFrame
    # Time Series features (e.g: Volume, Factor returns, Macro Indicators, Alternative Data)
    features: dict[str, pd.DataFrame] = field(default_factory=dict)
    # Known Future Covariates (e.g., scheduled macro events, earnings call)
    future_features: dict[str, pd.DataFrame] = field(default_factory=dict)
    # Cross Sectional Data (e.g: Market Caps, Sector Mappings)
    cross_sectional: pd.DataFrame | None = None
    # Risk free rate (Contant or Time Series)
    risk_free_rate: pd.Series | float = 0.0
    # Risk aversion rate (0: Most risk taking - 1: Most conservative)
    risk_aversion: pd.Series | float = 1.0
    # Optional metadata & relational (T x N x N) feature contracts
    feature_metadata: dict[str, FeatureMeta] = field(default_factory=dict)
    relational_features: dict[str, RelationalTensor] = field(default_factory=dict)
    # Multi-currency FX metadata contract
    base_currency: str = "USD"
    prices_in_local_currency: bool = False

    def __post_init__(self) -> None:
        if not self.assets and self.prices is not None and not self.prices.empty:
            self.assets = list(self.prices.columns)
        self.validate_alignment()

    @classmethod
    def from_prices(
        cls,
        prices: pd.DataFrame,
        *,
        risk_free_rate: float | pd.Series = 0.0,
        sectors: Mapping[str, str] | pd.Series | None = None,
        features: dict[str, pd.DataFrame] | None = None,
    ) -> "MarketData":
        """
        Convenience constructor that wraps a price DataFrame into a validated
        `MarketData` container (coercing string/date indices to a sorted `DatetimeIndex`).
        """
        if not isinstance(prices, pd.DataFrame) or prices.empty:
            raise ValueError("'prices' must be a non-empty pandas DataFrame.")

        clean_prices = prices.copy()
        if not isinstance(clean_prices.index, pd.DatetimeIndex):
            try:
                clean_prices.index = pd.to_datetime(clean_prices.index)
            except (TypeError, ValueError):
                pass
        clean_prices = clean_prices.sort_index()

        cross_sectional: pd.DataFrame | None = None
        if sectors is not None:
            sector_series = (
                sectors
                if isinstance(sectors, pd.Series)
                else pd.Series(dict(sectors), dtype="object")
            )
            cross_sectional = pd.DataFrame(
                {"sector": sector_series.reindex(clean_prices.columns)},
                index=clean_prices.columns,
            )

        return cls(
            prices=clean_prices,
            features=dict(features) if features is not None else {},
            cross_sectional=cross_sectional,
            risk_free_rate=risk_free_rate,
        )

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        *,
        date_col: str | int = 0,
        risk_free_rate: float | pd.Series = 0.0,
        sectors: Mapping[str, str] | pd.Series | None = None,
        **read_csv_kwargs: Any,
    ) -> "MarketData":
        """
        Loads a wide CSV file of asset prices (dates as index, tickers as columns)
        directly into a `MarketData` container.
        """
        df = pd.read_csv(path, index_col=date_col, parse_dates=True, **read_csv_kwargs)
        return cls.from_prices(
            df,
            risk_free_rate=risk_free_rate,
            sectors=sectors,
        )

    def validate_alignment(self) -> None:
        """
        Ensures Time Series Data aligns perfectly to prevent look-ahead bias.
        """
        for feat_name, df_feat in self.features.items():
            if not self.prices.index.equals(df_feat.index):
                raise ValueError(
                    f"Data misalignment: Feature: {feat_name} index does not perfectly match 'prices' index."
                )

        for feat_name, df_feat in list(self.future_features.items()):
            t_len = len(self.prices.index)
            if (
                t_len > 0
                and len(df_feat.index) > t_len
                and df_feat.index[0] < self.prices.index[0]
                and self.prices.index[0] in df_feat.index
            ):
                df_feat = df_feat.loc[self.prices.index[0] :]
                self.future_features[feat_name] = df_feat
            if len(df_feat.index) < t_len or not df_feat.index[:t_len].equals(
                self.prices.index
            ):
                raise ValueError(
                    f"Data misaligment: Future feature '{feat_name}' is missing historical dates."
                )

        if isinstance(self.risk_free_rate, pd.Series) and not self.prices.index.equals(
            self.risk_free_rate.index
        ):
            raise ValueError(
                "Data misalignment: 'risk_free_rate' series index does not perfectly match 'prices' index."
            )

        if isinstance(self.risk_aversion, pd.Series) and not self.prices.index.equals(
            self.risk_aversion.index
        ):
            raise ValueError(
                "Data misalignment: 'risk_aversion' series index does not perfectly match 'prices' index."
            )

        for rel_name, rel_tensor in self.relational_features.items():
            if len(self.assets) > 0 and rel_tensor.n_assets != len(self.assets):
                raise ValueError(
                    f"Data misalignment: Relational feature '{rel_name}' has {rel_tensor.n_assets} "
                    f"assets, expected {len(self.assets)}."
                )
            if (
                isinstance(self.prices.index, pd.DatetimeIndex)
                and len(self.prices.index) > 0
                and len(rel_tensor) > 0
            ):
                last_price_ts = _align_timestamp_to_index(
                    pd.Timestamp(self.prices.index[-1]), rel_tensor.timestamps
                )
                if rel_tensor.timestamps[-1] > last_price_ts:
                    raise ValueError(
                        f"Data misalignment: Relational feature '{rel_name}' contains future snapshot "
                        f"{rel_tensor.timestamps[-1]} past prices end {last_price_ts}."
                    )

    def infer_feature_scope(self, key: str) -> FeatureScope:
        """Resolve whether a feature key has ASSET, MACRO, or RELATIONAL scope."""
        if key in self.feature_metadata:
            return self.feature_metadata[key].scope
        if key in self.relational_features:
            return FeatureScope.RELATIONAL
        if key in self.features:
            df_feat = self.features[key]
            cols = [str(c) for c in df_feat.columns]
            if len(self.assets) > 0 and set(cols).issuperset(set(self.assets)):
                return FeatureScope.ASSET
            return FeatureScope.MACRO
        raise KeyError(f"Feature '{key}' not found in MarketData.")

    def slice_time(
        self,
        end_date: pd.Timestamp,
        lookback: int | None = None,
        horizon_steps: int = 0,
    ) -> "MarketData":
        """
        Returns a new MarketData instance safely sliced for a backtest window.

        Note: ``lookback`` counts price observations (rows), not returns, so
        ``lookback=120`` yields ``119`` periodic returns (pass ``121`` for ``120`` returns).
        """
        sliced_prices = self.prices.loc[:end_date]
        if lookback is not None:
            sliced_prices = sliced_prices.iloc[-lookback:]
        if self.prices.attrs:
            sliced_prices = sliced_prices.copy()
            sliced_prices.attrs.update(self.prices.attrs)

        sliced_features: dict[str, pd.DataFrame] = {}
        for name, feat in self.features.items():
            sliced_feat = feat.loc[:end_date]
            if lookback is not None:
                sliced_feat = sliced_feat.iloc[-lookback:]
            sliced_features[name] = sliced_feat

        sliced_futures: dict[str, pd.DataFrame] = {}
        for name, feat in self.future_features.items():
            if feat.index.has_duplicates:
                raise ValueError(
                    f"Duplicate timestamps found in future_features['{name}']"
                    "Time series indices must be strictly unique."
                )
            if len(sliced_prices.index) > 0 and sliced_prices.index[0] in feat.index:
                start_ts = sliced_prices.index[0]
                feat_from_start = feat.loc[start_ts:]
                if horizon_steps > 0:
                    sliced_futures[name] = feat_from_start.iloc[
                        : len(sliced_prices) + horizon_steps
                    ]
                else:
                    sliced_futures[name] = feat_from_start
            elif end_date in feat.index:
                loc = feat.index.get_loc(end_date)
                assert isinstance(loc, int)
                start_loc = max(0, (loc - lookback + 1)) if lookback else 0
                end_loc = loc + 1 + horizon_steps
                sliced_futures[name] = feat.iloc[start_loc:end_loc]
            else:
                sliced_futures[name] = feat.loc[:end_date]

        sliced_rf = self.risk_free_rate
        if isinstance(self.risk_free_rate, pd.Series):
            sliced_rf = self.risk_free_rate.loc[:end_date]
            if lookback is not None:
                sliced_rf = sliced_rf.iloc[-lookback:]

        sliced_ra = self.risk_aversion
        if isinstance(self.risk_aversion, pd.Series):
            sliced_ra = self.risk_aversion.loc[:end_date]
            if lookback is not None:
                sliced_ra = sliced_ra.iloc[-lookback:]

        start_ts = sliced_prices.index[0] if len(sliced_prices.index) > 0 else None
        sliced_relational = {
            name: rel.slice_time(
                end_date=end_date,
                start_date=start_ts,
            )
            for name, rel in self.relational_features.items()
        }

        return self.__class__(
            assets=list(self.assets),
            prices=sliced_prices,
            features=sliced_features,
            future_features=sliced_futures,
            cross_sectional=self.cross_sectional,
            risk_free_rate=sliced_rf,
            risk_aversion=sliced_ra,
            feature_metadata=dict(self.feature_metadata),
            relational_features=sliced_relational,
            base_currency=self.base_currency,
            prices_in_local_currency=self.prices_in_local_currency,
        )

    def to_base_currency_prices(
        self, fx_spot_key: str = CovariateKey.FX_SPOT.value
    ) -> pd.DataFrame:
        """Convert asset prices to ``self.base_currency`` using ``features[fx_spot_key]``.

        When ``prices_in_local_currency`` is False, returns a copy of ``self.prices``.
        Otherwise requires ``cross_sectional['currency']`` and translates foreign-currency
        columns via ``spot_rate`` (quoted as base-currency units per 1 foreign unit).
        """
        if not self.prices_in_local_currency:
            return self.prices.copy()

        if (
            self.cross_sectional is None
            or "currency" not in self.cross_sectional.columns
        ):
            raise ValueError(
                "MarketData.prices_in_local_currency=True requires "
                "cross_sectional['currency'] to map assets to currencies."
            )

        out = self.prices.copy()
        ccy_series = self.cross_sectional["currency"].reindex(out.columns)
        foreign_cols = [
            col
            for col in out.columns
            if pd.notna(ccy_series[col]) and str(ccy_series[col]) != self.base_currency
        ]
        if not foreign_cols:
            return out

        if fx_spot_key not in self.features:
            raise ValueError(
                f"MarketData.features['{fx_spot_key}'] is required to convert foreign-currency "
                f"assets {foreign_cols} into base_currency='{self.base_currency}'."
            )

        fx_df = self.features[fx_spot_key]
        for col in foreign_cols:
            ccy = str(ccy_series[col])
            if ccy not in fx_df.columns:
                raise ValueError(
                    f"FX spot series for currency '{ccy}' (asset '{col}') is missing "
                    f"from MarketData.features['{fx_spot_key}']."
                )
            out[col] = out[col].to_numpy(dtype=np.float64) * fx_df[ccy].to_numpy(
                dtype=np.float64
            )
        return out

    def get_returns(self, log_returns: bool = False) -> pd.DataFrame:
        return compute_clean_returns(self.prices, log_returns=log_returns)

    def extract_covariates(
        self,
        mode: CovariateMode = CovariateMode.AUTO,
        covariate_keys: Sequence[CovariateKey | str] | None = None,
        horizon: int | None = None,
        dtype: Any = np.float32,
        return_channel_names: bool = False,
    ) -> Any:
        """
        Standardized, optional exogenous covariate extractor shared across `ApolloPFN`,
        `TimesFM-3`, and `Timestral`.

        Returns
        -------
        tuple[np.ndarray | None, np.ndarray | None] or tuple[np.ndarray | None, np.ndarray | None, list[str]]
            - `past_covariates`: shape `(C_past, T)` or `None` when no past covariates match
            - `future_covariates`: shape `(C_future, T + H)` or `None` when no future covariates match
            - `channel_names` (if `return_channel_names=True`): list of covariate channel labels
        """
        if mode == CovariateMode.NONE:
            if return_channel_names:
                return None, None, []
            return None, None

        assets_set = set(self.assets)
        selected_set = (
            {str(k.value if isinstance(k, CovariateKey) else k) for k in covariate_keys}
            if covariate_keys is not None
            else None
        )
        t_steps = len(self.prices)
        channel_names: list[str] = []

        def _should_include(key: str, df: pd.DataFrame) -> tuple[bool, bool]:
            str_key = str(key.value if isinstance(key, CovariateKey) else key)
            if selected_set is not None and str_key not in selected_set:
                return False, False
            if mode == CovariateMode.SELECTED and selected_set is None:
                return False, False
            if str_key in self.feature_metadata:
                scope = self.feature_metadata[str_key].scope
                if scope == FeatureScope.RELATIONAL:
                    return False, False
                is_asset_aligned = scope == FeatureScope.ASSET
            else:
                cols = [str(c) for c in df.columns]
                is_asset_aligned = len(cols) > 0 and set(cols).issuperset(assets_set)
            if mode == CovariateMode.ASSET_ONLY and not is_asset_aligned:
                return False, False
            if mode == CovariateMode.MACRO_ONLY and is_asset_aligned:
                return False, False
            return True, is_asset_aligned

        past_list: list[np.ndarray] = []
        if self.features:
            for feat_key, df_feat in self.features.items():
                inc, is_asset = _should_include(feat_key, df_feat)
                if not inc:
                    continue
                k_label = str(
                    feat_key.value if isinstance(feat_key, CovariateKey) else feat_key
                )
                if is_asset:
                    aligned = (
                        df_feat.reindex(index=self.prices.index, columns=self.assets)
                        .ffill()
                        .fillna(0.0)
                    )
                    for col in self.assets:
                        channel_names.append(f"{k_label}:{col}")
                else:
                    aligned = (
                        df_feat.reindex(index=self.prices.index).ffill().fillna(0.0)
                    )
                    for col in aligned.columns:
                        channel_names.append(f"{k_label}:{col}")
                past_list.append(
                    np.nan_to_num(
                        aligned.to_numpy(dtype=dtype).T, nan=0.0, posinf=0.0, neginf=0.0
                    )
                )

        past_cov = np.concatenate(past_list, axis=0) if past_list else None

        future_list: list[np.ndarray] = []
        if self.future_features:
            for feat_key, df_fut in self.future_features.items():
                inc, is_asset = _should_include(feat_key, df_fut)
                if not inc:
                    continue
                k_label = str(
                    feat_key.value if isinstance(feat_key, CovariateKey) else feat_key
                )
                df_fut_sliced = df_fut
                if (
                    len(self.prices.index) > 0
                    and len(df_fut.index) > 0
                    and df_fut.index[0] < self.prices.index[0]
                ):
                    df_fut_sliced = df_fut.loc[self.prices.index[0] :]

                if is_asset:
                    aligned_f = (
                        df_fut_sliced.reindex(columns=self.assets).ffill().fillna(0.0)
                    )
                    for col in self.assets:
                        channel_names.append(f"future_{k_label}:{col}")
                else:
                    aligned_f = df_fut_sliced.ffill().fillna(0.0)
                    for col in aligned_f.columns:
                        channel_names.append(f"future_{k_label}:{col}")
                arr = np.nan_to_num(
                    aligned_f.to_numpy(dtype=dtype).T, nan=0.0, posinf=0.0, neginf=0.0
                )
                if horizon is not None:
                    expected_len = t_steps + int(horizon)
                    if arr.shape[1] < expected_len:
                        pad_w = expected_len - arr.shape[1]
                        arr = np.pad(arr, ((0, 0), (0, pad_w)), mode="edge")
                    elif arr.shape[1] > expected_len:
                        arr = arr[:, :expected_len]
                future_list.append(arr)

        future_cov = np.concatenate(future_list, axis=0) if future_list else None

        if return_channel_names:
            return past_cov, future_cov, channel_names
        return past_cov, future_cov


@dataclass(kw_only=True)
class ScenarioMarketData:
    """
    Core 3D tensor container for multi-path synthetic futures in PyAlloq.
    Shapes:
        prices: (M, T, N) - M paths, T time steps, N assets
        returns: (M, T, N)
    """

    prices: np.ndarray
    returns: np.ndarray
    asset_names: list[str]
    initial_prices: np.ndarray | None = None
    timestamps: pd.Index = field(default_factory=lambda: pd.RangeIndex(0))
    features: dict[str, np.ndarray] = field(default_factory=dict)
    feature_columns: dict[str, list[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.n_paths, self.horizon, self.n_assets = self.prices.shape
        if len(self.timestamps) == 0:
            self.timestamps = pd.RangeIndex(start=0, stop=self.horizon, step=1)

    def get_cumulative_returns(self) -> np.ndarray:
        """
        Returns total cumulative asset returns of shape (M, N) over the full horizon,
        incorporating t=0 initial_prices when available.
        """
        final_prices = self.prices[:, -1, :]
        if self.initial_prices is not None:
            init_p = np.asarray(self.initial_prices, dtype=final_prices.dtype)
            return (final_prices - init_p) / init_p
        initial_prices = self.prices[:, 0, :]
        return (final_prices - initial_prices) / initial_prices

    def get_path(
        self, path_idx: int, feature_pipeline: object | None = None
    ) -> MarketData:
        """
        Slices the 3D tensor at index `path_idx` and returns a standard 2D MarketData
        object mathematically compatible with the existing StrategyPipeline.
        """
        path_prices = pd.DataFrame(
            self.prices[path_idx], index=self.timestamps, columns=self.asset_names
        )

        path_features: dict[str, pd.DataFrame] = {}
        for feature_name, feature_tensor in self.features.items():
            # Support for both asset-specific features (M, T, N) and exogenous macro features (M, T, K)
            if feature_tensor.ndim == 3 and feature_tensor.shape[0] == self.n_paths:
                if feature_name in self.feature_columns:
                    columns: list[str] | None = self.feature_columns[feature_name]
                elif feature_tensor.shape[2] == self.n_assets:
                    columns = self.asset_names
                else:
                    columns = None
                path_features[feature_name] = pd.DataFrame(
                    feature_tensor[path_idx], index=self.timestamps, columns=columns
                )

        market_data = MarketData(prices=path_prices, features=path_features)
        if feature_pipeline is not None and hasattr(feature_pipeline, "run"):
            market_data = feature_pipeline.run(market_data)
        return market_data
