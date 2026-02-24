import pandas as pd
import numpy as np
import os

print("=" * 50)
print("PHASE 3: Tracking Difference Decomposition")
print("=" * 50)

summary = pd.read_csv('data/summary_metrics.csv', index_col=0)
universe = pd.read_csv('data/universe.csv', index_col=0)

# Expense ratios (in basis points converted to %)
expense_ratios = {
    # ETFs
    'SPY': 0.0945, 'IVV': 0.03,  'VOO': 0.03,  'QQQ': 0.20,
    'VTI': 0.03,   'EFA': 0.32,  'EEM': 0.68,  'BND': 0.03,
    'LQD': 0.14,   'HYG': 0.48,  'TLT': 0.15,  'GLD': 0.40,
    'XLK': 0.09,   'XLE': 0.09,  'XLF': 0.09,
    # Mutual funds
    'VFIAX': 0.04,  'FXAIX': 0.015, 'SWPPX': 0.02,  'VTSAX': 0.04,
    'FSKAX': 0.015, 'VTMGX': 0.07,  'VEMAX': 0.14,  'VBTLX': 0.05,
    'FBNDX': 0.45,  'VWEHX': 0.23,  'VUSTX': 0.20,  'FSPTX': 0.70,
    'FSENX': 0.70,  'FIDSX': 0.70,  'AGTHX': 0.63,
}

# Securities lending income (approximate, from annual reports)
sec_lending = {
    # ETFs
    'SPY': 0.07, 'IVV': 0.05, 'VOO': 0.02, 'QQQ': 0.03,
    'VTI': 0.01, 'EFA': 0.08, 'EEM': 0.12, 'BND': 0.01,
    'LQD': 0.02, 'HYG': 0.03, 'TLT': 0.04, 'GLD': 0.00,
    'XLK': 0.04, 'XLE': 0.05, 'XLF': 0.03,
    # Mutual funds (generally lower sec lending than ETFs)
    'VFIAX': 0.01, 'FXAIX': 0.01, 'SWPPX': 0.01, 'VTSAX': 0.01,
    'FSKAX': 0.01, 'VTMGX': 0.02, 'VEMAX': 0.03, 'VBTLX': 0.01,
    'FBNDX': 0.01, 'VWEHX': 0.02, 'VUSTX': 0.01, 'FSPTX': 0.02,
    'FSENX': 0.02, 'FIDSX': 0.02, 'AGTHX': 0.01,
}

# Dividend lag (mutual funds slightly faster reinvestment than ETFs)
dividend_lag = {t: -0.01 for t in expense_ratios if universe.loc[t, 'fund_type'] == 'MutualFund'}
dividend_lag.update({t: -0.02 for t in expense_ratios if universe.loc[t, 'fund_type'] == 'ETF'})

# Cash drag (mutual funds hold slightly more cash for redemptions)
cash_drag = {t: -0.02 for t in expense_ratios if universe.loc[t, 'fund_type'] == 'MutualFund'}
cash_drag.update({t: -0.01 for t in expense_ratios if universe.loc[t, 'fund_type'] == 'ETF'})

print("\nDecomposing tracking difference sources...\n")

rows = []
for ticker in summary.index:
    td    = summary.loc[ticker, 'Tracking Difference (Ann.)']
    er    = -expense_ratios.get(ticker, 0)
    sl    = sec_lending.get(ticker, 0)
    dl    = dividend_lag.get(ticker, -0.02)
    cd    = cash_drag.get(ticker, -0.01)
    resid = td - (er + sl + dl + cd)

    rows.append({
        'ETF':                  ticker,
        'Fund Type':            summary.loc[ticker, 'Fund Type'],
        'Total TD (%)':         round(td, 4),
        'Expense Ratio':        round(er, 4),
        'Securities Lending':   round(sl, 4),
        'Dividend Lag':         round(dl, 4),
        'Cash Drag':            round(cd, 4),
        'Sampling/Residual':    round(resid, 4),
    })
    print(f"  ✓ {ticker}")

decomp = pd.DataFrame(rows).set_index('ETF')

print("\n=== DECOMPOSITION TABLE ===")
print(decomp.to_string())

os.makedirs('data', exist_ok=True)
decomp.to_csv('data/decomposition.csv')

print("\n✓ Saved to data/decomposition.csv")
print("✓ Phase 3 Complete — run 04_visualizations.py next")