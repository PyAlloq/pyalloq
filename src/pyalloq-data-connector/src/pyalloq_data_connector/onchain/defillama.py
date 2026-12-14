"""DeFiLlama zero-key on-chain stablecoin supply & protocol TVL connector."""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from typing import Any, Literal

import pandas as pd
from pyalloq_core.features import FeatureRole, FeatureScope

from pyalloq_data_connector.exogenous_base import BaseExogenousClient

DeFiLlamaMode = Literal["stablecoins", "protocol_tvl"]
_STABLECOINS_URL_TMPL = "https://stablecoins.llama.fi/stablecoincharts/{chain}"
_PROTOCOL_TVL_URL_TMPL = "https://api.llama.fi/protocol/{slug}"


class DeFiLlamaClient(BaseExogenousClient):
    """Zero-key on-chain liquidity connector via DeFiLlama public REST APIs.

    Supports:
    - ``mode="stablecoins"``: fetches total circulating peggedUSD stablecoin supply
      and causal 7-day percentage change (``stablecoin_supply``, ``stablecoin_supply_7d_pct``).
    - ``mode="protocol_tvl"``: fetches daily protocol TVL and causal 7-day percentage
      change (``tvl_usd``, ``tvl_7d_pct``) for ``protocol_slug``.

    Stamps ``release_timestamp`` conservatively at ``observation_date + 1 day``
    00:00 UTC (end-of-day UTC settlement).
    """

    scope = FeatureScope.MACRO
    role = FeatureRole.REGIME
    source = "defillama"
    default_frequency = "daily"
    default_availability_lag_minutes = 0

    def __init__(
        self,
        *,
        mode: DeFiLlamaMode = "stablecoins",
        chain: str = "all",
        protocol_slug: str = "aave",
        rate_limit_seconds: float = 0.2,
        **kwargs: object,
    ) -> None:
        if mode not in ("stablecoins", "protocol_tvl"):
            raise ValueError(
                "DeFiLlamaClient `mode` must be 'stablecoins' or 'protocol_tvl'."
            )
        super().__init__(rate_limit_seconds=rate_limit_seconds, **kwargs)  # type: ignore[arg-type]
        self.mode: DeFiLlamaMode = mode
        self.chain = str(chain).strip() or "all"
        self.protocol_slug = str(protocol_slug).strip()

    def value_columns(self, df: pd.DataFrame) -> tuple[str, ...]:
        if self.mode == "stablecoins":
            return ("stablecoin_supply", "stablecoin_supply_7d_pct")
        return ("tvl_usd", "tvl_7d_pct")

    def fetch_raw(
        self,
        start: dt.datetime,
        end: dt.datetime,
        *,
        tickers: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        if self.mode == "stablecoins":
            url = _STABLECOINS_URL_TMPL.format(chain=self.chain)
            payload = self._get_json(url)
            val_col, pct_col = "stablecoin_supply", "stablecoin_supply_7d_pct"
            items = payload if isinstance(payload, list) else []
        else:
            url = _PROTOCOL_TVL_URL_TMPL.format(slug=self.protocol_slug)
            payload = self._get_json(url)
            val_col, pct_col = "tvl_usd", "tvl_7d_pct"
            items = payload.get("tvl", []) if isinstance(payload, dict) else []

        cols = ["observation_date", "release_timestamp", val_col, pct_col]
        if not items:
            return pd.DataFrame(columns=cols)

        records: list[dict[str, Any]] = []
        for entry in items:
            if not isinstance(entry, dict):
                continue
            raw_epoch = entry.get("date")
            if raw_epoch is None:
                continue
            obs_dt = pd.Timestamp(int(float(raw_epoch)), unit="s", tz="UTC").normalize()
            if self.mode == "stablecoins":
                circ = (
                    entry.get("totalCirculatingUSD")
                    or entry.get("totalCirculating")
                    or {}
                )
                raw_val = circ.get("peggedUSD") if isinstance(circ, dict) else None
            else:
                raw_val = entry.get("totalLiquidityUSD")
            if raw_val is None:
                continue
            records.append(
                {
                    "observation_date": obs_dt,
                    "release_timestamp": obs_dt + pd.Timedelta(days=1),
                    val_col: float(raw_val),
                }
            )

        if not records:
            return pd.DataFrame(columns=cols)

        df = (
            pd.DataFrame(records)
            .sort_values("observation_date")
            .drop_duplicates(subset=["observation_date"], keep="last")
            .reset_index(drop=True)
        )
        df[pct_col] = df[val_col].pct_change(periods=7).fillna(0.0)
        return df[cols]


__all__ = ["DeFiLlamaClient", "DeFiLlamaMode"]
