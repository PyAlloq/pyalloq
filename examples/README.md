# PyAlloq Beginner Examples

New to PyAlloq? Work through these 4 short scripts (or open the interactive notebook) in order. Every example runs **offline in a few seconds** using the built-in simulated 6-ETF sample dataset (synthetic prices using real ETF tickers as labels only).

## Learning Path

| Step | File | What you will learn |
|---|---|---|
| 0 | [`00_quickstart.ipynb`](./00_quickstart.ipynb) | Interactive notebook covering data loading, allocation, backtesting, and comparison |
| 1 | [`01_first_portfolio.py`](./01_first_portfolio.py) | Load sample ETFs, compute Risk Parity & HRP weights, and convert to integer shares |
| 2 | [`02_backtest_and_compare.py`](./02_backtest_and_compare.py) | Run a walk-forward comparison across 4 baselines and export an HTML tear sheet |
| 3 | [`03_real_world_constraints.py`](./03_real_world_constraints.py) | Graduate to `MarkowitzAllocator` with position bounds, sector caps, and transaction costs |
| 4 | [`04_custom_strategy.py`](./04_custom_strategy.py) | Write a 15-line custom `BaseAllocator` and benchmark it against built-in presets |
| 5 | [`05_fama_french_scaling.py`](./05_fama_french_scaling.py) | Fetch 10, 30, and 49 Fama-French Industry Portfolios on demand and run FF5 factor attribution |

Run any script with:

```bash
uv run python examples/01_first_portfolio.py
```

## Ready for Institutional & Research Workflows?

Once you are comfortable with the basics above, check out [`scripts/README.md`](../scripts/README.md) for advanced multi-period MPC, Wasserstein DRO, Set Transformers, foundation ensembles, reinforcement learning, and agentic portfolio benchmarks.
