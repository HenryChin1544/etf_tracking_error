import yfinance as yf
import pandas as pd
import os

print("=" * 50)
print("PHASE 1: Downloading ETF & Benchmark Data")
print("=" * 50)

# ETFs with benchmarks
etf_universe = {
    'SPY': '^GSPC',
    'IVV': '^GSPC',
    'VOO': '^GSPC',
    'QQQ': '^NDX',
    'VTI': '^W5000',
    'EFA': 'ACWX',
    'EEM': 'VWO',
    'BND': 'AGG',
    'LQD': 'VCIT',
    'HYG': 'JNK',
    'TLT': '^TYX',
    'GLD': 'IAU',
    'XLK': 'VGT',
    'XLE': 'VDE',
    'XLF': 'VFH',
}

# Mutual funds with benchmarks
mutual_fund_universe = {
    'VFIAX': '^GSPC',   # Vanguard 500 Index Admiral
    'FXAIX': '^GSPC',   # Fidelity 500 Index
    'SWPPX': '^GSPC',   # Schwab S&P 500 Index
    'VTSAX': '^W5000',  # Vanguard Total Stock Admiral
    'FSKAX': '^W5000',  # Fidelity Total Market
    'VTMGX': 'ACWX',   # Vanguard Developed Markets
    'VEMAX': 'VWO',     # Vanguard Emerging Markets
    'VBTLX': 'AGG',     # Vanguard Total Bond Admiral
    'FBNDX': 'VCIT',    # Fidelity Investment Grade Bond
    'VWEHX': 'JNK',     # Vanguard High Yield Corp
    'VUSTX': '^TYX',    # Vanguard Long Term Treasury
    'FSPTX': 'VGT',     # Fidelity Select Technology
    'FSENX': 'VDE',     # Fidelity Select Energy
    'FIDSX': 'VFH',     # Fidelity Select Financial
    'AGTHX': '^GSPC',   # American Funds Growth (active)
}

START_DATE = '2011-06-01'
END_DATE   = '2026-02-20'

# Combine all tickers
all_tickers = list(set(
    list(etf_universe.keys()) +
    list(mutual_fund_universe.keys()) +
    list(etf_universe.values()) +
    list(mutual_fund_universe.values())
))

print(f"\nDownloading {len(all_tickers)} tickers from {START_DATE} to {END_DATE}...")
print("(This may take a moment with mutual funds included)\n")

raw = yf.download(all_tickers, start=START_DATE, end=END_DATE, auto_adjust=True)
prices = raw['Close']

# Flatten MultiIndex if needed
if isinstance(prices.columns, pd.MultiIndex):
    prices.columns = prices.columns.get_level_values(0)

# Forward fill missing values (mutual funds skip some ETF trading days)
prices = prices.ffill()

print(f"Downloaded {len(prices)} trading days")
print(f"Tickers retrieved: {sorted(list(prices.columns))}")

# Check for any completely missing tickers
all_expected = list(etf_universe.keys()) + list(mutual_fund_universe.keys())
missing = [t for t in all_expected if t not in prices.columns or prices[t].isna().all()]
if missing:
    print(f"\n⚠ WARNING: These tickers have no data: {missing}")
else:
    print("\n✓ All tickers downloaded successfully")

os.makedirs('data', exist_ok=True)
prices.to_csv('data/raw_prices.csv')

# Save universe mappings for use in later scripts
universe_df = pd.DataFrame([
    {'ticker': k, 'benchmark': v, 'fund_type': 'ETF'}
    for k, v in etf_universe.items()
] + [
    {'ticker': k, 'benchmark': v, 'fund_type': 'MutualFund'}
    for k, v in mutual_fund_universe.items()
])
universe_df.to_csv('data/universe.csv', index=False)

print("\n✓ Saved to data/raw_prices.csv")
print("✓ Saved fund universe to data/universe.csv")
print("✓ Phase 1 Complete — run 02_core_metrics.py next")