"""Example 1: Compute optimal weights and integer share orders in ~15 lines."""

import pyalloq as pq


def main() -> None:
    # 1. Load built-in offline ETFs (SPY, QQQ, TLT, GLD, EFA, VNQ)
    data = pq.load_sample_etfs()

    # 2. Compute portfolio weights with one-line presets
    rp_weights = pq.allocate(data, strategy="risk_parity")
    hrp_weights = pq.allocate(data, strategy="hrp")

    print("Risk Parity Weights (%):")
    print((rp_weights * 100).round(2).to_string())

    print("\nHRP Weights (%):")
    print((hrp_weights * 100).round(2).to_string())

    # 3. Turn weights into executable share counts for a $100,000 portfolio
    orders = pq.to_shares(rp_weights, data, capital=100_000)
    print("\nTarget Share Orders ($100,000 account):")
    print(orders.shares)
    print(f"Leftover cash: ${orders.leftover_cash:,.2f}")


if __name__ == "__main__":
    main()
