import pandas as pd
import numpy as np
import os

print("=" * 50)
print("PHASE 2: Computing Tracking Difference & Tracking Error")
print("=" * 50)

# Load prices and universe
prices = pd.read_csv('data/raw_prices.csv', index_col=0, parse_dates=True)
prices = prices.ffill()

universe = pd.read_csv('data/universe.csv')

print(f"Columns available: {list(prices.columns)}")

# Compute returns
returns = prices.pct_change(fill_method=None).dropna(how='all')

results = []

print("\nComputing metrics for each fund...\n")

for _, row in universe.iterrows():
    ticker    = row['ticker']
    benchmark = row['benchmark']
    fund_type = row['fund_type']

    if ticker not in returns.columns:
        print(f"  ✗ {ticker:<8} | NOT FOUND — skipping")
        continue
    if benchmark not in returns.columns:
        print(f"  ✗ {ticker:<8} | Benchmark {benchmark} NOT FOUND — skipping")
        continue

    # Align on dates where both have data
    diff = (returns[ticker] - returns[benchmark]).dropna()

    if len(diff) < 100:
        print(f"  ✗ {ticker:<8} | Insufficient data ({len(diff)} days) — skipping")
        continue

    td = diff.mean() * 252 * 100
    te = diff.std() * np.sqrt(252) * 100

    sign = '+' if td >= 0 else ''
    print(f"  ✓ {ticker:<8} [{fund_type:<10}] | TD: {sign}{td:.3f}% | TE: {te:.3f}%")
    results.append({
        'ticker':     ticker,
        'benchmark':  benchmark,
        'fund_type':  fund_type,
        'td':         round(td, 4),
        'te':         round(te, 4),
        'n_days':     len(diff),
    })

# Build summary DataFrame
summary = pd.DataFrame(results).set_index('ticker')
summary.columns = ['Benchmark', 'Fund Type', 'Tracking Difference (Ann.)', 'Tracking Error (Ann.)', 'N Days']

print("\n=== SUMMARY TABLE ===")
print(summary.sort_values('Tracking Error (Ann.)').to_string())

os.makedirs('data', exist_ok=True)
summary.to_csv('data/summary_metrics.csv')

print("\n✓ Saved to data/summary_metrics.csv")
print("✓ Phase 2 Complete — run 03_decomposition.py next")