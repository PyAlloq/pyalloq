"""Point-in-time and proxy entity mappers resolving vendor IDs to PyAlloq asset tickers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path

import pandas as pd
import requests


def _to_utc_ts_series(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, utc=True, errors="coerce")
    return parsed


class BaseEntityMapper(ABC):
    """Abstract interface resolving vendor entity identifiers to asset tickers."""

    @abstractmethod
    def resolve(
        self,
        raw_df: pd.DataFrame,
        *,
        id_col: str,
        as_of_col: str | None = None,
        out_col: str = "ticker",
    ) -> pd.DataFrame:
        """Resolve ``raw_df[id_col]`` into ``raw_df[out_col]``."""
        ...


class TabularSecurityMasterMapper(BaseEntityMapper):
    """Point-in-time security master mapper preventing survivorship and M&A lookahead.

    Resolves ``vendor_id`` using half-closed or closed effective date intervals
    ``[effective_start, effective_end]`` against ``as_of_col`` (falling back to
    ``observation_date`` or ``release_timestamp`` when available).
    """

    def __init__(
        self,
        mapping_df: pd.DataFrame,
        *,
        vendor_id_col: str = "vendor_id",
        ticker_col: str = "ticker",
        effective_start_col: str = "effective_start",
        effective_end_col: str = "effective_end",
        drop_unmapped: bool = True,
    ) -> None:
        required = {vendor_id_col, ticker_col}
        missing = required - set(mapping_df.columns)
        if missing:
            raise ValueError(
                f"mapping_df is missing required columns: {sorted(missing)}"
            )

        master = mapping_df.copy()
        master[vendor_id_col] = master[vendor_id_col].astype(str).str.strip()
        master[ticker_col] = master[ticker_col].astype(str).str.strip().str.upper()

        if effective_start_col in master.columns:
            master["_eff_start"] = _to_utc_ts_series(master[effective_start_col])
        else:
            master["_eff_start"] = pd.NaT

        if effective_end_col in master.columns:
            master["_eff_end"] = _to_utc_ts_series(master[effective_end_col])
        else:
            master["_eff_end"] = pd.NaT

        self.master = master
        self.vendor_id_col = vendor_id_col
        self.ticker_col = ticker_col
        self.drop_unmapped = bool(drop_unmapped)

        # Index by vendor_id for fast point-in-time lookup
        self._by_id: dict[str, list[tuple[pd.Timestamp, pd.Timestamp, str]]] = {}
        for _, row in master.iterrows():
            vid = str(row[vendor_id_col])
            tkr = str(row[ticker_col])
            s_ts = row["_eff_start"]
            e_ts = row["_eff_end"]
            self._by_id.setdefault(vid, []).append((s_ts, e_ts, tkr))

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        **kwargs: object,
    ) -> TabularSecurityMasterMapper:
        """Construct a mapper from a CSV security master table (preserving string IDs)."""
        vid_col = str(kwargs.get("vendor_id_col", "vendor_id"))
        tkr_col = str(kwargs.get("ticker_col", "ticker"))
        df = pd.read_csv(Path(path), dtype={vid_col: str, tkr_col: str})
        return cls(df, **kwargs)  # type: ignore[arg-type]

    @classmethod
    def from_parquet(
        cls,
        path: str | Path,
        **kwargs: object,
    ) -> TabularSecurityMasterMapper:
        """Construct a mapper from a Parquet security master table."""
        df = pd.read_parquet(Path(path))
        return cls(df, **kwargs)  # type: ignore[arg-type]

    def resolve(
        self,
        raw_df: pd.DataFrame,
        *,
        id_col: str,
        as_of_col: str | None = None,
        out_col: str = "ticker",
    ) -> pd.DataFrame:
        if id_col not in raw_df.columns:
            raise ValueError(f"raw_df is missing id_col '{id_col}'.")

        df = raw_df.copy()
        if df.empty:
            df[out_col] = pd.Series(dtype=object)
            return df

        ts_col = as_of_col
        if ts_col is None:
            if "observation_date" in df.columns:
                ts_col = "observation_date"
            elif "release_timestamp" in df.columns:
                ts_col = "release_timestamp"

        as_of_series: pd.Series | None = (
            _to_utc_ts_series(df[ts_col]) if ts_col and ts_col in df.columns else None
        )

        resolved_tickers: list[str | None] = []
        raw_ids = df[id_col].astype(str).str.strip().tolist()
        for idx_pos, vid in enumerate(raw_ids):
            candidates = self._by_id.get(vid)
            if not candidates:
                resolved_tickers.append(None)
                continue

            as_of_ts = (
                as_of_series.iloc[idx_pos] if as_of_series is not None else pd.NaT
            )
            matched: str | None = None
            for start_ts, end_ts, tkr in candidates:
                if pd.isna(as_of_ts):
                    matched = tkr
                    break
                after_start = pd.isna(start_ts) or as_of_ts >= start_ts
                before_end = pd.isna(end_ts) or as_of_ts <= end_ts
                if after_start and before_end:
                    matched = tkr
                    break
            resolved_tickers.append(matched)

        df[out_col] = resolved_tickers
        if self.drop_unmapped:
            df = df.dropna(subset=[out_col]).reset_index(drop=True)
        return df


DEFAULT_SECTOR_ETF_PROXIES: dict[str, str] = {
    "energy": "XLE",
    "crude_oil": "USO",
    "wti": "USO",
    "cl": "USO",
    "retail": "XRT",
    "ig_credit": "LQD",
    "hy_credit": "HYG",
    "treasury_long": "TLT",
    "sp500": "SPY",
    "es": "SPY",
    "nasdaq": "QQQ",
    "nq": "QQQ",
    "gold": "GLD",
    "gc": "GLD",
    "usd": "UUP",
    "dx": "UUP",
    "vix": "VIXY",
    "industrials": "XLI",
    "financials": "XLF",
    "tech": "XLK",
}


class SectorETFProxyMapper(BaseEntityMapper):
    """Maps macro, commodity, or sector tags onto liquid ETF proxies."""

    def __init__(
        self,
        overrides: Mapping[str, str] | None = None,
        *,
        drop_unmapped: bool = True,
    ) -> None:
        mapping = dict(DEFAULT_SECTOR_ETF_PROXIES)
        if overrides is not None:
            for k, v in overrides.items():
                mapping[str(k).strip().lower()] = str(v).strip().upper()
        self.mapping = mapping
        self.drop_unmapped = bool(drop_unmapped)

    def resolve(
        self,
        raw_df: pd.DataFrame,
        *,
        id_col: str,
        as_of_col: str | None = None,
        out_col: str = "ticker",
    ) -> pd.DataFrame:
        if id_col not in raw_df.columns:
            raise ValueError(f"raw_df is missing id_col '{id_col}'.")
        df = raw_df.copy()
        if df.empty:
            df[out_col] = pd.Series(dtype=object)
            return df

        normalized = df[id_col].astype(str).str.strip().str.lower()
        df[out_col] = normalized.map(self.mapping)
        if self.drop_unmapped:
            df = df.dropna(subset=[out_col]).reset_index(drop=True)
        return df


_OPENFIGI_MAPPING_URL = "https://api.openfigi.com/v3/mapping"
_SEC_COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
_DEFAULT_SEC_USER_AGENT = "PyAlloqResearch contact@alloq-alpha.com"


class OpenFIGIMapper(BaseEntityMapper):
    """Resolve CUSIP, ISIN, or FIGI identifiers to equity tickers via OpenFIGI v3.

    Batches unique identifiers per request, caches resolved symbols in memory,
    and optionally authenticates via ``X-OPENFIGI-APIKEY`` for higher rate limits.
    """

    def __init__(
        self,
        *,
        id_type: str = "ID_CUSIP",
        api_key: str | None = None,
        session: requests.Session | None = None,
        batch_size: int = 100,
        drop_unmapped: bool = True,
        timeout: float = 30.0,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        self.id_type = str(id_type).strip()
        self.api_key = api_key
        self.session = session
        self.batch_size = int(batch_size)
        self.drop_unmapped = bool(drop_unmapped)
        self.timeout = float(timeout)
        self._cache: dict[tuple[str, str], str | None] = {}

    def _lookup_batch(self, values: list[str]) -> None:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["X-OPENFIGI-APIKEY"] = self.api_key
        requester = self.session if self.session is not None else requests

        for i in range(0, len(values), self.batch_size):
            chunk = values[i : i + self.batch_size]
            body = [{"idType": self.id_type, "idValue": v} for v in chunk]
            resp = requester.post(
                _OPENFIGI_MAPPING_URL,
                json=body,
                headers=headers,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            payload = resp.json()
            if not isinstance(payload, list):
                continue
            for req_val, item in zip(chunk, payload, strict=False):
                ticker_val: str | None = None
                if isinstance(item, dict) and isinstance(item.get("data"), list):
                    for candidate in item["data"]:
                        if not isinstance(candidate, dict):
                            continue
                        raw_tkr = candidate.get("ticker")
                        if raw_tkr:
                            ticker_val = str(raw_tkr).strip().upper()
                            break
                self._cache[(self.id_type, req_val)] = ticker_val

    def resolve(
        self,
        raw_df: pd.DataFrame,
        *,
        id_col: str,
        as_of_col: str | None = None,
        out_col: str = "ticker",
    ) -> pd.DataFrame:
        if id_col not in raw_df.columns:
            raise ValueError(f"raw_df is missing id_col '{id_col}'.")
        df = raw_df.copy()
        if df.empty:
            df[out_col] = pd.Series(dtype=object)
            return df

        vals = df[id_col].astype(str).str.strip().tolist()
        missing = sorted(
            {v for v in vals if v and (self.id_type, v) not in self._cache}
        )
        if missing:
            self._lookup_batch(missing)

        df[out_col] = [self._cache.get((self.id_type, v)) for v in vals]
        if self.drop_unmapped:
            df = df.dropna(subset=[out_col]).reset_index(drop=True)
        return df


class EDGARCIKMapper(BaseEntityMapper):
    """Resolve SEC 10-digit CIKs to equity tickers using ``company_tickers.json``.

    .. warning::
        SEC ``company_tickers.json`` reflects **current** active ticker-to-CIK
        assignments only and carries survivorship and ticker-rename bias (e.g.,
        ``FB`` -> ``META``). For true historical point-in-time backtesting, use
        :class:`TabularSecurityMasterMapper`.
    """

    def __init__(
        self,
        *,
        user_agent: str = _DEFAULT_SEC_USER_AGENT,
        session: requests.Session | None = None,
        cik_to_ticker: Mapping[str, str] | None = None,
        drop_unmapped: bool = True,
        timeout: float = 30.0,
    ) -> None:
        if not user_agent or not user_agent.strip():
            raise ValueError("SEC EDGAR requires a non-empty User-Agent header.")
        self.user_agent = user_agent.strip()
        self.session = session
        self.drop_unmapped = bool(drop_unmapped)
        self.timeout = float(timeout)
        self._cik_to_ticker: dict[str, str] = {}
        if cik_to_ticker is not None:
            for k, v in cik_to_ticker.items():
                digits = "".join(ch for ch in str(k) if ch.isdigit())
                if digits:
                    self._cik_to_ticker[digits.zfill(10)] = str(v).strip().upper()
        self._loaded = False

    @staticmethod
    def _norm_cik(raw_cik: object) -> str | None:
        digits = "".join(ch for ch in str(raw_cik) if ch.isdigit())
        return digits.zfill(10) if digits else None

    def _ensure_loaded(self, needed: list[str]) -> None:
        if self._loaded or all(c in self._cik_to_ticker for c in needed):
            return
        requester = self.session if self.session is not None else requests
        resp = requester.get(
            _SEC_COMPANY_TICKERS_URL,
            headers={"User-Agent": self.user_agent},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        if isinstance(payload, dict):
            for entry in payload.values():
                if not isinstance(entry, dict):
                    continue
                cik_norm = self._norm_cik(entry.get("cik_str", ""))
                tkr = str(entry.get("ticker", "")).strip().upper()
                if cik_norm and tkr and cik_norm not in self._cik_to_ticker:
                    self._cik_to_ticker[cik_norm] = tkr
        self._loaded = True

    def resolve(
        self,
        raw_df: pd.DataFrame,
        *,
        id_col: str,
        as_of_col: str | None = None,
        out_col: str = "ticker",
    ) -> pd.DataFrame:
        if id_col not in raw_df.columns:
            raise ValueError(f"raw_df is missing id_col '{id_col}'.")
        df = raw_df.copy()
        if df.empty:
            df[out_col] = pd.Series(dtype=object)
            return df

        norm_ciks = [self._norm_cik(v) for v in df[id_col].tolist()]
        needed = [c for c in norm_ciks if c is not None]
        if needed:
            self._ensure_loaded(needed)

        df[out_col] = [
            self._cik_to_ticker.get(c) if c is not None else None for c in norm_ciks
        ]
        if self.drop_unmapped:
            df = df.dropna(subset=[out_col]).reset_index(drop=True)
        return df


__all__ = [
    "DEFAULT_SECTOR_ETF_PROXIES",
    "BaseEntityMapper",
    "EDGARCIKMapper",
    "OpenFIGIMapper",
    "SectorETFProxyMapper",
    "TabularSecurityMasterMapper",
]
