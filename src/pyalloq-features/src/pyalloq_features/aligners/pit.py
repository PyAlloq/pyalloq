"""Bitemporal Point-in-Time and scheduled-event aligners for multi-frequency data."""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace

import numpy as np
import pandas as pd
from pyalloq_core.clock import DecisionClock
from pyalloq_core.data import MarketData
from pyalloq_core.exogenous import ExogenousDataset
from pyalloq_core.features import FeatureMeta, FeatureRole, FeatureScope

from pyalloq_features.core.base import BaseFeatureTransformer


def _resolve_clock(
    clock: DecisionClock | None,
    availability_lag_minutes: int | None,
) -> DecisionClock:
    base = clock or DecisionClock()
    if availability_lag_minutes is not None:
        return replace(base, availability_lag_minutes=int(availability_lag_minutes))
    return base


class PointInTimeAligner(BaseFeatureTransformer):
    """Strict bitemporal Point-in-Time (PiT) aligner for multi-frequency external sources.

    Enforces ``release_timestamp + availability_lag <= decision_timestamp`` via
    :class:`DecisionClock`, resolves bitemporal revisions per ``observation_date``,
    emits paired ``*_age_days`` staleness channels, optional ``*_revision_delta``,
    and optional ``max_staleness_days`` expiration.
    """

    def __init__(
        self,
        raw_df: pd.DataFrame,
        value_cols: Sequence[str] | str,
        *,
        release_col: str = "release_timestamp",
        obs_date_col: str = "observation_date",
        ticker_col: str | None = None,
        clock: DecisionClock | None = None,
        availability_lag_minutes: int | None = None,
        prefix: str = "",
        out_name: str | None = None,
        emit_age: bool = True,
        emit_revision_delta: bool = False,
        max_staleness_days: float | None = None,
        emit_stale_flag: bool = False,
        role: FeatureRole = FeatureRole.CONTEXT,
        source: str = "external",
        frequency: str = "irregular",
    ) -> None:
        self.raw_df = raw_df.copy()
        self.value_cols: tuple[str, ...] = (
            (value_cols,) if isinstance(value_cols, str) else tuple(value_cols)
        )
        if not self.value_cols:
            raise ValueError("PointInTimeAligner requires at least one value column.")

        self.release_col = release_col
        self.obs_date_col = obs_date_col
        self.ticker_col = ticker_col
        self.clock = _resolve_clock(clock, availability_lag_minutes)
        self.prefix = prefix
        self.out_name = out_name
        self.emit_age = bool(emit_age)
        self.emit_revision_delta = bool(emit_revision_delta)
        self.max_staleness_days = (
            float(max_staleness_days) if max_staleness_days is not None else None
        )
        self.emit_stale_flag = bool(emit_stale_flag)
        self.role = role
        self.source = source
        self.frequency = frequency
        self.scope = (
            FeatureScope.ASSET if ticker_col is not None else FeatureScope.MACRO
        )
        self.requires = ()
        self.requires_fit = False

        required_cols = {self.release_col, self.obs_date_col, *self.value_cols}
        if self.ticker_col is not None:
            required_cols.add(self.ticker_col)
        missing = required_cols - set(self.raw_df.columns)
        if missing:
            raise ValueError(f"raw_df is missing required columns: {sorted(missing)}")

        self.produces = tuple(self._planned_output_keys())

    @classmethod
    def from_exogenous(
        cls,
        dataset: ExogenousDataset,
        *,
        clock: DecisionClock | None = None,
        availability_lag_minutes: int | None = None,
        prefix: str = "",
        out_name: str | None = None,
        emit_age: bool = True,
        emit_revision_delta: bool = False,
        max_staleness_days: float | None = None,
        emit_stale_flag: bool = False,
    ) -> PointInTimeAligner:
        """Construct a :class:`PointInTimeAligner` directly from an :class:`ExogenousDataset`."""
        lag = (
            dataset.availability_lag_minutes
            if availability_lag_minutes is None
            else int(availability_lag_minutes)
        )
        return cls(
            raw_df=dataset.data,
            value_cols=dataset.value_cols,
            release_col=dataset.release_col,
            obs_date_col=dataset.obs_date_col,
            ticker_col=dataset.ticker_col,
            clock=clock,
            availability_lag_minutes=lag,
            prefix=prefix,
            out_name=out_name,
            emit_age=emit_age,
            emit_revision_delta=emit_revision_delta,
            max_staleness_days=max_staleness_days,
            emit_stale_flag=emit_stale_flag,
            role=dataset.role,
            source=dataset.source,
            frequency=dataset.frequency,
        )

    def _macro_base_key(self) -> str:
        if self.out_name is not None:
            return self.out_name
        if len(self.value_cols) == 1:
            return f"{self.prefix}{self.value_cols[0]}"
        stripped = self.prefix.rstrip("_")
        return stripped if stripped else "macro_pit"

    def _planned_output_keys(self) -> list[str]:
        keys: list[str] = []
        if self.ticker_col is not None:
            for col in self.value_cols:
                base = f"{self.prefix}{col}"
                keys.append(base)
                if self.emit_age:
                    keys.append(f"{base}_age_days")
                if self.emit_revision_delta:
                    keys.append(f"{base}_revision_delta")
                if self.emit_stale_flag:
                    keys.append(f"{base}_is_stale")
        else:
            base = self._macro_base_key()
            keys.append(base)
            if self.emit_age:
                keys.append(f"{base}_age_days")
            if self.emit_revision_delta:
                keys.append(f"{base}_revision_delta")
            if self.emit_stale_flag:
                keys.append(f"{base}_is_stale")
        return keys

    def _align_single_series(
        self,
        records_df: pd.DataFrame,
        decision_times: list[dt.datetime],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Align a single bitemporal series onto ``decision_times``.

        Returns `(values, age_days, revision_delta, stale_flag)` where
        `values` and `revision_delta` have shape `(T, K)` and `age_days`, `stale_flag`
        have shape `(T,)`.
        """
        t_len = len(decision_times)
        k_len = len(self.value_cols)
        vals_out = np.full((t_len, k_len), np.nan, dtype=np.float64)
        age_out = np.full(t_len, np.nan, dtype=np.float64)
        rev_out = np.full((t_len, k_len), np.nan, dtype=np.float64)
        stale_out = np.ones(t_len, dtype=np.float64)

        if records_df.empty or t_len == 0:
            return vals_out, age_out, rev_out, stale_out

        lag = self.clock.availability_lag
        eff_releases: list[dt.datetime] = []
        obs_dates: list[dt.datetime] = []
        for raw_rel, raw_obs in zip(
            records_df[self.release_col], records_df[self.obs_date_col], strict=True
        ):
            eff_releases.append(self.clock.normalize_timestamp(raw_rel) + lag)
            obs_dates.append(self.clock.normalize_timestamp(raw_obs))

        val_matrix = records_df[list(self.value_cols)].to_numpy(dtype=np.float64)
        order = sorted(
            range(len(eff_releases)),
            key=lambda i: (eff_releases[i], obs_dates[i], i),
        )

        # State tracking per observation date for bitemporal revision deltas
        vintages: dict[dt.datetime, np.ndarray] = {}
        latest_obs_dt: dt.datetime | None = None
        current_vals = np.full(k_len, np.nan, dtype=np.float64)
        current_rev = np.full(k_len, np.nan, dtype=np.float64)

        ptr = 0
        n_rec = len(order)

        for t_idx, dec_ts in enumerate(decision_times):
            while ptr < n_rec:
                rec_i = order[ptr]
                if eff_releases[rec_i] > dec_ts:
                    break
                obs_dt = obs_dates[rec_i]
                row_vals = val_matrix[rec_i]

                prev_vals = vintages.get(obs_dt)
                vintages[obs_dt] = row_vals.copy()

                if latest_obs_dt is None or obs_dt > latest_obs_dt:
                    latest_obs_dt = obs_dt
                    current_vals = row_vals.copy()
                    current_rev = np.zeros(k_len, dtype=np.float64)
                elif obs_dt == latest_obs_dt:
                    if prev_vals is not None:
                        current_rev = row_vals - prev_vals
                    else:
                        current_rev = np.zeros(k_len, dtype=np.float64)
                    current_vals = row_vals.copy()

                ptr += 1

            if latest_obs_dt is None:
                continue

            age_days = max(0.0, (dec_ts - latest_obs_dt).total_seconds() / 86400.0)
            age_out[t_idx] = age_days
            is_stale = (
                self.max_staleness_days is not None
                and age_days > self.max_staleness_days
            )
            if is_stale:
                stale_out[t_idx] = 1.0
                vals_out[t_idx] = np.nan
                rev_out[t_idx] = np.nan
            else:
                stale_out[t_idx] = 0.0
                vals_out[t_idx] = current_vals
                rev_out[t_idx] = current_rev

        return vals_out, age_out, rev_out, stale_out

    def transform(self, data: MarketData) -> MarketData:
        idx = data.prices.index
        assets = list(data.prices.columns)
        decision_times = [self.clock.resolve_decision_time(ts) for ts in idx]

        out_features: dict[str, pd.DataFrame] = {}
        out_meta: dict[str, FeatureMeta] = {}

        if self.ticker_col is not None:
            t_len = len(idx)
            n_assets = len(assets)
            k_len = len(self.value_cols)

            val_cube = np.full((t_len, n_assets, k_len), np.nan, dtype=np.float64)
            rev_cube = np.full((t_len, n_assets, k_len), np.nan, dtype=np.float64)
            age_mat = np.full((t_len, n_assets), np.nan, dtype=np.float64)
            stale_mat = np.ones((t_len, n_assets), dtype=np.float64)

            grouped = {str(t): grp for t, grp in self.raw_df.groupby(self.ticker_col)}
            for j, ticker in enumerate(assets):
                grp = grouped.get(str(ticker))
                if grp is None or grp.empty:
                    continue
                vals, ages, revs, stales = self._align_single_series(
                    grp, decision_times
                )
                val_cube[:, j, :] = vals
                rev_cube[:, j, :] = revs
                age_mat[:, j] = ages
                stale_mat[:, j] = stales

            for k_idx, col in enumerate(self.value_cols):
                base = f"{self.prefix}{col}"
                age_key = f"{base}_age_days" if self.emit_age else None
                rev_key = f"{base}_revision_delta"
                stale_key = f"{base}_is_stale"

                out_features[base] = pd.DataFrame(
                    val_cube[:, :, k_idx], index=idx, columns=assets, dtype=np.float64
                )
                out_meta[base] = FeatureMeta(
                    name=base,
                    scope=FeatureScope.ASSET,
                    role=self.role,
                    source=self.source,
                    frequency=self.frequency,
                    is_causal=True,
                    requires_fit=False,
                    staleness_key=age_key,
                )

                if self.emit_age and age_key is not None:
                    out_features[age_key] = pd.DataFrame(
                        age_mat, index=idx, columns=assets, dtype=np.float64
                    )
                    out_meta[age_key] = FeatureMeta(
                        name=age_key,
                        scope=FeatureScope.ASSET,
                        role=FeatureRole.STALENESS,
                        source=self.source,
                        frequency=self.frequency,
                        is_causal=True,
                        requires_fit=False,
                    )

                if self.emit_revision_delta:
                    out_features[rev_key] = pd.DataFrame(
                        rev_cube[:, :, k_idx],
                        index=idx,
                        columns=assets,
                        dtype=np.float64,
                    )
                    out_meta[rev_key] = FeatureMeta(
                        name=rev_key,
                        scope=FeatureScope.ASSET,
                        role=self.role,
                        source=self.source,
                        frequency=self.frequency,
                        is_causal=True,
                        requires_fit=False,
                        staleness_key=age_key,
                    )

                if self.emit_stale_flag:
                    out_features[stale_key] = pd.DataFrame(
                        stale_mat, index=idx, columns=assets, dtype=np.float64
                    )
                    out_meta[stale_key] = FeatureMeta(
                        name=stale_key,
                        scope=FeatureScope.ASSET,
                        role=FeatureRole.STALENESS,
                        source=self.source,
                        frequency=self.frequency,
                        is_causal=True,
                        requires_fit=False,
                    )
        else:
            vals, ages, revs, stales = self._align_single_series(
                self.raw_df, decision_times
            )
            base = self._macro_base_key()
            age_key = f"{base}_age_days" if self.emit_age else None
            rev_key = f"{base}_revision_delta"
            stale_key = f"{base}_is_stale"

            out_features[base] = pd.DataFrame(
                vals, index=idx, columns=list(self.value_cols), dtype=np.float64
            )
            out_meta[base] = FeatureMeta(
                name=base,
                scope=FeatureScope.MACRO,
                role=self.role,
                source=self.source,
                frequency=self.frequency,
                is_causal=True,
                requires_fit=False,
                staleness_key=age_key,
            )

            if self.emit_age and age_key is not None:
                out_features[age_key] = pd.DataFrame(
                    {age_key: ages}, index=idx, dtype=np.float64
                )
                out_meta[age_key] = FeatureMeta(
                    name=age_key,
                    scope=FeatureScope.MACRO,
                    role=FeatureRole.STALENESS,
                    source=self.source,
                    frequency=self.frequency,
                    is_causal=True,
                    requires_fit=False,
                )

            if self.emit_revision_delta:
                rev_cols = [f"{c}_revision_delta" for c in self.value_cols]
                out_features[rev_key] = pd.DataFrame(
                    revs, index=idx, columns=rev_cols, dtype=np.float64
                )
                out_meta[rev_key] = FeatureMeta(
                    name=rev_key,
                    scope=FeatureScope.MACRO,
                    role=self.role,
                    source=self.source,
                    frequency=self.frequency,
                    is_causal=True,
                    requires_fit=False,
                    staleness_key=age_key,
                )

            if self.emit_stale_flag:
                out_features[stale_key] = pd.DataFrame(
                    {stale_key: stales}, index=idx, dtype=np.float64
                )
                out_meta[stale_key] = FeatureMeta(
                    name=stale_key,
                    scope=FeatureScope.MACRO,
                    role=FeatureRole.STALENESS,
                    source=self.source,
                    frequency=self.frequency,
                    is_causal=True,
                    requires_fit=False,
                )

        return self._attach(data, features=out_features, metadata=out_meta)


class EventScheduleAligner(BaseFeatureTransformer):
    """Aligns scheduled events (FOMC, earnings, expiries) into past decay & future countdowns.

    - Realized events (``event_timestamp <= decision_timestamp``) emit exponential
      post-event decay and ``days_since_event`` into ``MarketData.features``.
    - Scheduled future events (``event_timestamp > decision_timestamp`` and causally
      known via ``known_from_timestamp <= decision_timestamp`` when supplied) emit
      ``days_to_next_event`` and pre-event decay into ``MarketData.future_features``.
    """

    role = FeatureRole.EVENT
    requires_fit = False

    def __init__(
        self,
        events_df: pd.DataFrame,
        *,
        event_col: str = "event_timestamp",
        ticker_col: str | None = None,
        known_from_col: str | None = None,
        clock: DecisionClock | None = None,
        availability_lag_minutes: int | None = None,
        prefix: str = "event",
        post_half_life_days: float = 5.0,
        pre_half_life_days: float = 5.0,
        emit_future: bool = True,
        source: str = "calendar",
        frequency: str = "event",
    ) -> None:
        self.events_df = events_df.copy()
        self.event_col = event_col
        self.ticker_col = ticker_col
        self.known_from_col = known_from_col
        self.clock = _resolve_clock(clock, availability_lag_minutes)
        self.prefix = prefix
        self.post_half_life_days = max(0.1, float(post_half_life_days))
        self.pre_half_life_days = max(0.1, float(pre_half_life_days))
        self.emit_future = bool(emit_future)
        self.source = source
        self.frequency = frequency
        self.scope = (
            FeatureScope.ASSET if ticker_col is not None else FeatureScope.MACRO
        )

        if self.event_col not in self.events_df.columns:
            raise ValueError(f"events_df missing required column '{self.event_col}'.")
        if (
            self.ticker_col is not None
            and self.ticker_col not in self.events_df.columns
        ):
            raise ValueError(f"events_df missing ticker column '{self.ticker_col}'.")
        if (
            self.known_from_col is not None
            and self.known_from_col not in self.events_df.columns
        ):
            raise ValueError(
                f"events_df missing known_from column '{self.known_from_col}'."
            )

        self.produces = (
            f"{self.prefix}_post_decay",
            f"{self.prefix}_days_since",
        )

    def _compute_series(
        self,
        grp: pd.DataFrame,
        decision_times: list[dt.datetime],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        t_len = len(decision_times)
        post_decay = np.zeros(t_len, dtype=np.float64)
        days_since = np.full(t_len, np.nan, dtype=np.float64)
        pre_decay = np.zeros(t_len, dtype=np.float64)
        days_to_next = np.full(t_len, np.nan, dtype=np.float64)

        if grp.empty or t_len == 0:
            return post_decay, days_since, pre_decay, days_to_next

        lag = self.clock.availability_lag
        events_utc = [self.clock.normalize_timestamp(v) for v in grp[self.event_col]]
        if self.known_from_col is not None:
            known_utc: list[dt.datetime | None] = [
                self.clock.normalize_timestamp(v) + lag
                for v in grp[self.known_from_col]
            ]
        else:
            known_utc = [None] * len(events_utc)

        paired = sorted(zip(events_utc, known_utc, strict=True), key=lambda p: p[0])
        ln2 = math.log(2.0)

        for i, dec_ts in enumerate(decision_times):
            last_past: dt.datetime | None = None
            first_future: dt.datetime | None = None

            for ev_ts, kf_ts in paired:
                if ev_ts <= dec_ts:
                    # Event already occurred; verify release visibility if known_from_col given
                    if kf_ts is None or kf_ts <= dec_ts:
                        last_past = ev_ts
                elif first_future is None and (kf_ts is None or kf_ts <= dec_ts):
                    first_future = ev_ts

            if last_past is not None:
                d_since = max(0.0, (dec_ts - last_past).total_seconds() / 86400.0)
                days_since[i] = d_since
                post_decay[i] = math.exp(-ln2 * d_since / self.post_half_life_days)

            if first_future is not None:
                d_to = max(0.0, (first_future - dec_ts).total_seconds() / 86400.0)
                days_to_next[i] = d_to
                pre_decay[i] = math.exp(-ln2 * d_to / self.pre_half_life_days)

        return post_decay, days_since, pre_decay, days_to_next

    def transform(self, data: MarketData) -> MarketData:
        idx = data.prices.index
        assets = list(data.prices.columns)
        decision_times = [self.clock.resolve_decision_time(ts) for ts in idx]

        post_key = f"{self.prefix}_post_decay"
        since_key = f"{self.prefix}_days_since"
        pre_key = f"{self.prefix}_pre_decay"
        to_next_key = f"{self.prefix}_days_to_next"

        out_features: dict[str, pd.DataFrame] = {}
        out_future: dict[str, pd.DataFrame] = {}
        out_meta: dict[str, FeatureMeta] = {}

        if self.ticker_col is not None:
            t_len = len(idx)
            n_assets = len(assets)
            post_mat = np.zeros((t_len, n_assets), dtype=np.float64)
            since_mat = np.full((t_len, n_assets), np.nan, dtype=np.float64)
            pre_mat = np.zeros((t_len, n_assets), dtype=np.float64)
            to_next_mat = np.full((t_len, n_assets), np.nan, dtype=np.float64)

            grouped = {
                str(t): grp for t, grp in self.events_df.groupby(self.ticker_col)
            }
            for j, ticker in enumerate(assets):
                grp = grouped.get(str(ticker))
                if grp is None or grp.empty:
                    continue
                p_dec, d_sin, f_dec, d_to = self._compute_series(grp, decision_times)
                post_mat[:, j] = p_dec
                since_mat[:, j] = d_sin
                pre_mat[:, j] = f_dec
                to_next_mat[:, j] = d_to

            out_features[post_key] = pd.DataFrame(
                post_mat, index=idx, columns=assets, dtype=np.float64
            )
            out_features[since_key] = pd.DataFrame(
                since_mat, index=idx, columns=assets, dtype=np.float64
            )
            if self.emit_future:
                out_future[pre_key] = pd.DataFrame(
                    pre_mat, index=idx, columns=assets, dtype=np.float64
                )
                out_future[to_next_key] = pd.DataFrame(
                    to_next_mat, index=idx, columns=assets, dtype=np.float64
                )
        else:
            p_dec, d_sin, f_dec, d_to = self._compute_series(
                self.events_df, decision_times
            )
            out_features[post_key] = pd.DataFrame(
                {post_key: p_dec}, index=idx, dtype=np.float64
            )
            out_features[since_key] = pd.DataFrame(
                {since_key: d_sin}, index=idx, dtype=np.float64
            )
            if self.emit_future:
                out_future[pre_key] = pd.DataFrame(
                    {pre_key: f_dec}, index=idx, dtype=np.float64
                )
                out_future[to_next_key] = pd.DataFrame(
                    {to_next_key: d_to}, index=idx, dtype=np.float64
                )

        for k in (post_key, since_key):
            out_meta[k] = FeatureMeta(
                name=k,
                scope=self.scope,
                role=FeatureRole.EVENT,
                source=self.source,
                frequency=self.frequency,
                is_causal=True,
                requires_fit=False,
                staleness_key=since_key if k == post_key else None,
            )

        return self._attach(
            data,
            features=out_features,
            future_features=out_future if self.emit_future else None,
            metadata=out_meta,
        )


class ExogenousFeatureBridge(BaseFeatureTransformer):
    """Align one or more :class:`ExogenousDataset` objects onto ``MarketData`` in a FeaturePipeline.

    Preserves causal release-lag alignment, ``FeatureMeta`` provenance, and
    optionally computes point-in-time ``market_cap = shares_outstanding * prices``
    from aligned shares outstanding.
    """

    scope = FeatureScope.ASSET
    role = FeatureRole.CONTEXT
    requires = ()
    requires_fit = False

    def __init__(
        self,
        datasets: Sequence[ExogenousDataset],
        *,
        clock: DecisionClock | None = None,
        prefixes: Mapping[str, str] | None = None,
        emit_age: bool = True,
        emit_revision_delta: bool = False,
        max_staleness_days: float | None = None,
        emit_stale_flag: bool = False,
        compute_market_cap: bool = False,
        shares_key: str = "shares_outstanding",
    ) -> None:
        if not datasets:
            raise ValueError("ExogenousFeatureBridge requires at least one dataset.")
        self.datasets = list(datasets)
        self.clock = clock or DecisionClock()
        self.prefixes = dict(prefixes) if prefixes is not None else {}
        self.emit_age = bool(emit_age)
        self.emit_revision_delta = bool(emit_revision_delta)
        self.max_staleness_days = max_staleness_days
        self.emit_stale_flag = bool(emit_stale_flag)
        self.compute_market_cap = bool(compute_market_cap)
        self.shares_key = str(shares_key)

        self.aligners: list[PointInTimeAligner] = []
        produced: list[str] = []
        for ds in self.datasets:
            pfx = self.prefixes.get(ds.source, "")
            macro_out_name = (
                ds.source
                if (ds.ticker_col is None and len(ds.value_cols) > 1 and not pfx)
                else None
            )
            aligner = PointInTimeAligner.from_exogenous(
                ds,
                clock=self.clock,
                prefix=pfx,
                out_name=macro_out_name,
                emit_age=self.emit_age,
                emit_revision_delta=self.emit_revision_delta,
                max_staleness_days=self.max_staleness_days,
                emit_stale_flag=self.emit_stale_flag,
            )
            self.aligners.append(aligner)
            for key in aligner.produces:
                if key not in produced:
                    produced.append(key)

        if self.compute_market_cap and "market_cap" not in produced:
            produced.append("market_cap")

        self.produces = tuple(produced)

    def transform(self, data: MarketData) -> MarketData:
        working = data
        for aligner in self.aligners:
            working = aligner.transform(working)

        if self.compute_market_cap and self.shares_key in working.features:
            shares_df = working.features[self.shares_key].reindex(
                index=working.prices.index, columns=working.prices.columns
            )
            mkt_cap_df = shares_df.astype(np.float64) * working.prices.astype(
                np.float64
            )
            meta = FeatureMeta(
                name="market_cap",
                scope=FeatureScope.ASSET,
                role=FeatureRole.CONTEXT,
                source="computed_pit_market_cap",
                frequency="daily",
                is_causal=True,
                requires_fit=False,
                dependencies=(self.shares_key,),
            )
            working = self._attach(
                working,
                features={"market_cap": mkt_cap_df},
                metadata={"market_cap": meta},
            )
        return working


__all__ = ["EventScheduleAligner", "ExogenousFeatureBridge", "PointInTimeAligner"]
