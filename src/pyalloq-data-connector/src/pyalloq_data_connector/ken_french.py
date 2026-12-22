"""On-demand fetcher and parser for the Kenneth R. French Data Library."""

from __future__ import annotations

import datetime as dt
import io
import os
import re
import zipfile
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import requests
from pyalloq_core.data import MarketData

KEN_FRENCH_BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"

IndustryCount = Literal[10, 30, 49]
FrenchFreq = Literal["daily", "monthly"]
IndustryWeighting = Literal["value", "equal"]
FactorModel = Literal["ff3", "ff5"]

_INDUSTRY_ARCHIVES: dict[tuple[int, str], str] = {
    (10, "monthly"): "10_Industry_Portfolios_CSV.zip",
    (10, "daily"): "10_Industry_Portfolios_daily_CSV.zip",
    (30, "monthly"): "30_Industry_Portfolios_CSV.zip",
    (30, "daily"): "30_Industry_Portfolios_daily_CSV.zip",
    (49, "monthly"): "49_Industry_Portfolios_CSV.zip",
    (49, "daily"): "49_Industry_Portfolios_daily_CSV.zip",
}

_FACTOR_ARCHIVES: dict[tuple[str, str], str] = {
    ("ff3", "monthly"): "F-F_Research_Data_Factors_CSV.zip",
    ("ff3", "daily"): "F-F_Research_Data_Factors_daily_CSV.zip",
    ("ff5", "monthly"): "F-F_Research_Data_5_Factors_2x3_CSV.zip",
    ("ff5", "daily"): "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
}

_DATE_PATTERNS: dict[str, re.Pattern[str]] = {
    "daily": re.compile(r"^\d{8}$"),
    "monthly": re.compile(r"^\d{6}$"),
}


def _default_cache_dir() -> Path:
    env_dir = os.environ.get("PYALLOQ_CACHE_DIR")
    if env_dir:
        return Path(env_dir) / "ken_french"
    return Path.home() / ".cache" / "pyalloq" / "ken_french"


def _to_naive_timestamp(val: str | dt.date | dt.datetime) -> pd.Timestamp:
    ts = pd.Timestamp(val)
    if ts.tzinfo is not None:
        return ts.tz_localize(None)
    return ts


def _slice_date_range(
    df: pd.DataFrame,
    start: str | dt.date | dt.datetime | None,
    end: str | dt.date | dt.datetime | None,
) -> pd.DataFrame:
    out = df
    if start is not None:
        start_ts = _to_naive_timestamp(start)
        out = out.loc[out.index >= start_ts]
    if end is not None:
        end_ts = _to_naive_timestamp(end)
        out = out.loc[out.index <= end_ts]
    return out


class KenFrenchClient:
    """
    On-demand client for the Kenneth R. French Data Library (Dartmouth Tuck).

    Downloads public ``.zip`` CSV archives on first use and caches them locally
    under ``~/.cache/pyalloq/ken_french`` (or ``$PYALLOQ_CACHE_DIR/ken_french``),
    keeping package wheels free of bundled historical data.
    """

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        use_cache: bool = True,
        timeout: float = 30.0,
    ) -> None:
        self.cache_dir = (
            Path(cache_dir) if cache_dir is not None else _default_cache_dir()
        )
        self.use_cache = bool(use_cache)
        self.timeout = float(timeout)

    def _fetch_zip_bytes(
        self, archive_name: str, *, force_refresh: bool = False
    ) -> bytes:
        cache_path = self.cache_dir / archive_name
        if self.use_cache and not force_refresh and cache_path.is_file():
            return cache_path.read_bytes()

        url = f"{KEN_FRENCH_BASE_URL}{archive_name}"
        try:
            resp = requests.get(url, timeout=self.timeout)
            resp.raise_for_status()
            payload = resp.content
        except requests.RequestException as exc:
            raise RuntimeError(
                f"Failed to download {archive_name} from Kenneth French Data Library "
                f"({url}): {exc}. For offline prototyping, use pyalloq.load_sample_etfs()."
            ) from exc

        if self.use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.with_suffix(".zip.tmp")
            tmp_path.write_bytes(payload)
            tmp_path.replace(cache_path)

        return payload

    @staticmethod
    def _extract_csv_text(zip_bytes: bytes) -> str:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            names = zf.namelist()
            if not names:
                raise ValueError("Downloaded Kenneth French zip archive is empty.")
            csv_candidates = [n for n in names if n.lower().endswith(".csv")]
            target = csv_candidates[0] if csv_candidates else names[0]
            raw = zf.read(target)
        try:
            return raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            return raw.decode("latin-1")

    @staticmethod
    def _parse_french_tables(
        csv_text: str, *, freq: FrenchFreq
    ) -> list[tuple[str, pd.DataFrame]]:
        date_re = _DATE_PATTERNS[freq]
        lines = csv_text.splitlines()
        tables: list[tuple[str, pd.DataFrame]] = []

        i = 0
        n_lines = len(lines)
        while i < n_lines:
            stripped = lines[i].strip()
            parts = [p.strip() for p in stripped.split(",")]
            if len(parts) >= 2 and date_re.match(parts[0]):
                header_idx = i - 1
                if header_idx < 0:
                    i += 1
                    continue

                header_parts = [c.strip() for c in lines[header_idx].split(",")]
                col_names = header_parts[1:]
                if not col_names or any(c == "" for c in col_names):
                    # Fallback if blank column names appear; name generically if needed
                    col_names = [
                        c if c else f"Col_{idx}" for idx, c in enumerate(col_names)
                    ]

                title = ""
                for back in range(header_idx - 1, max(-1, header_idx - 6), -1):
                    cand = lines[back].strip()
                    if cand and not cand.startswith(","):
                        title = cand
                        break

                date_strs: list[str] = []
                rows: list[list[float]] = []
                n_cols = len(col_names)
                j = i
                while j < n_lines:
                    row_line = lines[j].strip()
                    if not row_line:
                        break
                    row_parts = [p.strip() for p in row_line.split(",")]
                    if len(row_parts) < n_cols + 1 or not date_re.match(row_parts[0]):
                        break
                    try:
                        vals = [float(x) for x in row_parts[1 : 1 + n_cols]]
                    except ValueError:
                        break
                    date_strs.append(row_parts[0])
                    rows.append(vals)
                    j += 1

                if rows:
                    arr = np.asarray(rows, dtype=np.float64)
                    sentinel_mask = np.isclose(arr, -99.99, atol=1e-4) | np.isclose(
                        arr, -999.0, atol=1e-4
                    )
                    arr = np.where(sentinel_mask, np.nan, arr) / 100.0

                    if freq == "daily":
                        idx = pd.to_datetime(date_strs, format="%Y%m%d")
                    else:
                        idx = pd.to_datetime(
                            date_strs, format="%Y%m"
                        ) + pd.offsets.MonthEnd(0)

                    df = pd.DataFrame(arr, index=idx, columns=col_names)
                    df.index.name = "Date"
                    tables.append((title, df))
                i = j
            else:
                i += 1

        if not tables:
            raise ValueError(
                f"No {freq} return tables found in Kenneth French CSV payload."
            )
        return tables

    def get_factors(
        self,
        model: FactorModel = "ff5",
        *,
        freq: FrenchFreq = "daily",
        start: str | dt.date | dt.datetime | None = None,
        end: str | dt.date | dt.datetime | None = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """
        Fetch Fama-French 3-factor (``"ff3"``) or 5-factor (``"ff5"``) returns plus ``RF``.

        Returns decimal periodic returns (e.g. ``0.01`` = 1%).
        """
        if model not in ("ff3", "ff5"):
            raise ValueError(
                f"Unsupported factor model {model!r}. Expected 'ff3' or 'ff5'."
            )
        if freq not in ("daily", "monthly"):
            raise ValueError(
                f"Unsupported freq {freq!r}. Expected 'daily' or 'monthly'."
            )

        archive = _FACTOR_ARCHIVES[(model, freq)]
        zip_bytes = self._fetch_zip_bytes(archive, force_refresh=force_refresh)
        csv_text = self._extract_csv_text(zip_bytes)
        tables = self._parse_french_tables(csv_text, freq=freq)
        df = tables[0][1]
        return _slice_date_range(df, start, end)

    def get_industry_returns(
        self,
        n_industries: IndustryCount = 49,
        *,
        freq: FrenchFreq = "daily",
        weighting: IndustryWeighting = "value",
        start: str | dt.date | dt.datetime | None = None,
        end: str | dt.date | dt.datetime | None = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """
        Fetch Fama-French 10, 30, or 49 Industry Portfolio periodic decimal returns.
        """
        if n_industries not in (10, 30, 49):
            raise ValueError(
                f"Unsupported n_industries={n_industries!r}. Expected 10, 30, or 49."
            )
        if freq not in ("daily", "monthly"):
            raise ValueError(
                f"Unsupported freq {freq!r}. Expected 'daily' or 'monthly'."
            )
        if weighting not in ("value", "equal"):
            raise ValueError(
                f"Unsupported weighting {weighting!r}. Expected 'value' or 'equal'."
            )

        archive = _INDUSTRY_ARCHIVES[(n_industries, freq)]
        zip_bytes = self._fetch_zip_bytes(archive, force_refresh=force_refresh)
        csv_text = self._extract_csv_text(zip_bytes)
        tables = self._parse_french_tables(csv_text, freq=freq)

        selected_df: pd.DataFrame | None = None
        for title, df in tables:
            low = title.lower()
            if weighting in low and "return" in low:
                selected_df = df
                break
        if selected_df is None:
            for title, df in tables:
                if weighting in title.lower():
                    selected_df = df
                    break
        if selected_df is None:
            fallback_idx = 0 if weighting == "value" else min(1, len(tables) - 1)
            selected_df = tables[fallback_idx][1]

        return _slice_date_range(selected_df, start, end)

    def get_industry_market_data(
        self,
        n_industries: IndustryCount = 49,
        *,
        freq: FrenchFreq = "daily",
        weighting: IndustryWeighting = "value",
        start: str | dt.date | dt.datetime | None = None,
        end: str | dt.date | dt.datetime | None = None,
        factors: FactorModel | None = "ff5",
        dropna_assets: bool = True,
        force_refresh: bool = False,
    ) -> MarketData:
        """
        Load Kenneth French industry portfolios as a ``MarketData`` object.

        Converts periodic returns into cumulative wealth indices anchored at 100.0
        one period before ``rets.index[0]`` so that ``MarketData.get_returns()`` recovers
        every requested period's return including the first.
        When ``factors`` is ``"ff3"`` or ``"ff5"``, attaches annualized ``RF`` to
        ``MarketData.risk_free_rate`` and factor returns (excluding ``RF``) to
        ``MarketData.features[f"{factors}_factors"]``.
        """
        rets = self.get_industry_returns(
            n_industries=n_industries,
            freq=freq,
            weighting=weighting,
            start=start,
            end=end,
            force_refresh=force_refresh,
        )

        if dropna_assets:
            rets = rets.dropna(axis=1, how="any")
            if rets.empty or rets.shape[1] == 0:
                raise ValueError(
                    "No industry portfolios remained without missing values in the requested date range. "
                    "Try a later `start` date (e.g. '1970-01-01') or pass dropna_assets=False."
                )

        features: dict[str, pd.DataFrame] = {}
        risk_free_rate: pd.Series | float = 0.0

        if factors is not None:
            ff = self.get_factors(
                model=factors,
                freq=freq,
                start=start,
                end=end,
                force_refresh=force_refresh,
            )
            common_idx = rets.index.intersection(ff.index)
            if common_idx.empty:
                raise ValueError(
                    "No overlapping dates between industry portfolios and Fama-French factors."
                )
            rets = rets.loc[common_idx]
            ff = ff.loc[common_idx]

            ann_factor = 252.0 if freq == "daily" else 12.0
            if "RF" in ff.columns:
                risk_free_rate = (ff["RF"] * ann_factor).astype(float)
            factor_cols = [c for c in ff.columns if c != "RF"]
            if factor_cols:
                features[f"{factors}_factors"] = ff[factor_cols].astype(float)

        if rets.empty:
            raise ValueError(
                "Selected date range produced an empty industry return panel."
            )

        first_ts = pd.Timestamp(rets.index[0])
        anchor_ts = (
            first_ts - pd.offsets.MonthEnd(1)
            if freq == "monthly"
            else first_ts - pd.offsets.BDay(1)
        )
        full_index = pd.DatetimeIndex([anchor_ts], name=rets.index.name).append(
            rets.index
        )

        if dropna_assets:
            wealth = 100.0 * (1.0 + rets).cumprod()
            anchor_row = pd.DataFrame(
                100.0,
                index=pd.DatetimeIndex([anchor_ts], name=rets.index.name),
                columns=rets.columns,
                dtype=float,
            )
            prices = pd.concat([anchor_row, wealth])
        else:
            price_cols: dict[str, pd.Series] = {}
            for col in rets.columns:
                s = rets[col].dropna()
                if s.empty:
                    price_cols[str(col)] = pd.Series(
                        np.nan, index=full_index, dtype=float
                    )
                else:
                    col_wealth = 100.0 * (1.0 + s).cumprod()
                    col_series = col_wealth.reindex(full_index)
                    pos = full_index.get_loc(s.index[0])
                    assert isinstance(pos, int)
                    col_series.iloc[pos - 1] = 100.0
                    price_cols[str(col)] = col_series
            prices = pd.DataFrame(price_cols, index=full_index)

        if isinstance(risk_free_rate, pd.Series):
            risk_free_rate = risk_free_rate.reindex(full_index).bfill()
        if features:
            features = {
                k: df_f.reindex(full_index, fill_value=0.0)
                for k, df_f in features.items()
            }

        return MarketData(
            prices=prices,
            features=features,
            risk_free_rate=risk_free_rate,
        )


__all__ = [
    "KEN_FRENCH_BASE_URL",
    "FactorModel",
    "FrenchFreq",
    "IndustryCount",
    "IndustryWeighting",
    "KenFrenchClient",
]
