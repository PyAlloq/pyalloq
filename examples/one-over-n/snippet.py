import numpy as np
import pyalloq as pq
from pyalloq_backtest.metrics import ledoit_wolf_sharpe_diff

# 49 industries, monthly. Downloads once, then reads the local cache.
data = pq.load_fama_french_industries(
    49, freq="monthly", start="1969-07-31", factors="ff3"
)

report = pq.compare(
    data,
    strategies=["equal_weight", "risk_parity", "hrp", "min_vol"],
    lookback=121,  # 121 prices = 120 monthly returns
    cost_bps=10,
)

rf = data.risk_free_rate / 12
excess = {
    name: (res.returns - rf).dropna().loc["2004-12":]
    for name, res in report.results.items()
}

for name, x in excess.items():
    sharpe = x.mean() / x.std() * np.sqrt(12)
    test = ledoit_wolf_sharpe_diff(x, excess["equal_weight"], ann_factor=12)
    print(f"{name:13} Sharpe {sharpe:.2f}  p-value vs 1/N {test.p_value:.2f}")
