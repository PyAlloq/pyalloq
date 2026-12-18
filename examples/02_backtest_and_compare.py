"""Example 2: Walk-forward backtest comparison + interactive HTML tear sheet."""

from pathlib import Path

import pyalloq as pq


def main() -> None:
    data = pq.load_sample_etfs()

    # Compare 4 beginner-friendly strategies with monthly rebalancing and 10 bps costs
    report = pq.compare(
        data,
        strategies=["equal_weight", "risk_parity", "hrp", "min_vol"],
        rebalance="ME",
        cost_bps=10.0,
    )

    print("Walk-Forward Strategy Comparison:")
    print(report.summary().round(4).to_string())

    # Save an interactive HTML report you can open in any browser
    out_path = Path("examples_output/comparison_report.html")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_html(out_path)
    print(f"\nSaved interactive tear sheet to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
