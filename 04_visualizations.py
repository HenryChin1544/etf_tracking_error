import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import yfinance as yf
import os

os.makedirs('outputs', exist_ok=True)
style = 'seaborn-v0_8-whitegrid'

summary = pd.read_csv('data/summary_metrics.csv', index_col=0)
decomp  = pd.read_csv('data/decomposition.csv',   index_col=0)
universe = pd.read_csv('data/universe.csv', index_col=0)

# Color scheme by fund type
def get_colors(index):
    colors = []
    for t in index:
        ft = summary.loc[t, 'Fund Type'] if t in summary.index else 'ETF'
        if ft == 'MutualFund':
            colors.append('#2196F3')   # blue for mutual funds
        else:
            colors.append('#FF9800')   # orange for ETFs
    return colors

# ── CHART 1: Tracking Error Ranked ──────────────────────────────────────────
print("Generating Chart 1...")
with plt.style.context(style):
    fig, ax = plt.subplots(figsize=(12, 10))
    df = summary.sort_values('Tracking Error (Ann.)')
    colors = get_colors(df.index)
    bars = ax.barh(df.index, df['Tracking Error (Ann.)'], color=colors, edgecolor='white', linewidth=0.5)
    ax.axvline(df['Tracking Error (Ann.)'].mean(), color='red', linestyle='--', linewidth=1.2, label='Average TE')
    ax.set_xlabel('Annualized Tracking Error (%)', fontsize=12)
    ax.set_title('Tracking Error by Fund (2011–2026)\nOrange = ETF | Blue = Mutual Fund', fontsize=14, fontweight='bold')
    etf_patch = mpatches.Patch(color='#FF9800', label='ETF')
    mf_patch  = mpatches.Patch(color='#2196F3', label='Mutual Fund')
    ax.legend(handles=[etf_patch, mf_patch, plt.Line2D([0],[0], color='red', linestyle='--', label='Average TE')], fontsize=10)
    plt.tight_layout()
    plt.savefig('outputs/chart1_tracking_error_ranked.png', dpi=150)
    plt.close()
print("  ✓ Saved chart1_tracking_error_ranked.png")

# ── CHART 2: Expense Ratio vs Tracking Difference ───────────────────────────
print("Generating Chart 2...")
expense_ratios = {
    'SPY': 0.0945,'IVV': 0.03, 'VOO': 0.03, 'QQQ': 0.20,
    'VTI': 0.03,  'EFA': 0.32, 'EEM': 0.68, 'BND': 0.03,
    'LQD': 0.14,  'HYG': 0.48, 'TLT': 0.15, 'GLD': 0.40,
    'XLK': 0.09,  'XLE': 0.09, 'XLF': 0.09,
    'VFIAX':0.04, 'FXAIX':0.015,'SWPPX':0.02,'VTSAX':0.04,
    'FSKAX':0.015,'VTMGX':0.07,'VEMAX':0.14,'VBTLX':0.05,
    'FBNDX':0.45, 'VWEHX':0.23,'VUSTX':0.20,'FSPTX':0.70,
    'FSENX':0.70, 'FIDSX':0.70,'AGTHX':0.63,
}
with plt.style.context(style):
    fig, ax = plt.subplots(figsize=(11, 7))
    for ticker in summary.index:
        if ticker not in expense_ratios:
            continue
        er = expense_ratios[ticker]
        td = summary.loc[ticker, 'Tracking Difference (Ann.)']
        ft = summary.loc[ticker, 'Fund Type']
        color  = '#2196F3' if ft == 'MutualFund' else '#FF9800'
        marker = 's' if ft == 'MutualFund' else 'o'
        ax.scatter(er, td, color=color, marker=marker, s=80, zorder=3)
        ax.annotate(ticker, (er, td), textcoords='offset points', xytext=(5, 3), fontsize=7)
    ax.axhline(0, color='gray', linewidth=0.8, linestyle='--')
    ax.set_xlabel('Expense Ratio (%)', fontsize=12)
    ax.set_ylabel('Tracking Difference (Ann. %)', fontsize=12)
    ax.set_title('Expense Ratio vs Tracking Difference\nCircle = ETF | Square = Mutual Fund', fontsize=14, fontweight='bold')
    etf_patch = mpatches.Patch(color='#FF9800', label='ETF')
    mf_patch  = mpatches.Patch(color='#2196F3', label='Mutual Fund')
    ax.legend(handles=[etf_patch, mf_patch], fontsize=10)
    plt.tight_layout()
    plt.savefig('outputs/chart2_er_vs_td_scatter.png', dpi=150)
    plt.close()
print("  ✓ Saved chart2_er_vs_td_scatter.png")

# ── CHART 3: Decomposition Stacked Bar ──────────────────────────────────────
print("Generating Chart 3...")
with plt.style.context(style):
    fig, ax = plt.subplots(figsize=(16, 8))
    components = ['Expense Ratio', 'Securities Lending', 'Dividend Lag', 'Cash Drag', 'Alpha/Residual']
    decomp2 = decomp.rename(columns={'Sampling/Residual': 'Alpha/Residual'})
    colors_comp = ['#e74c3c', '#2ecc71', '#f39c12', '#9b59b6', '#3498db']
    bottom_pos = np.zeros(len(decomp2))
    bottom_neg = np.zeros(len(decomp2))
    x = np.arange(len(decomp2))
    for col, color in zip(components, colors_comp):
        if col not in decomp2.columns:
            continue
        vals = decomp2[col].values.astype(float)
        pos_vals = np.where(vals > 0, vals, 0)
        neg_vals = np.where(vals < 0, vals, 0)
        ax.bar(x, pos_vals, bottom=bottom_pos, color=color, label=col, edgecolor='white', linewidth=0.3)
        ax.bar(x, neg_vals, bottom=bottom_neg, color=color, edgecolor='white', linewidth=0.3)
        bottom_pos += pos_vals
        bottom_neg += neg_vals
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(decomp2.index, rotation=45, ha='right', fontsize=8)
    # Color x labels by fund type
    for label, ticker in zip(ax.get_xticklabels(), decomp2.index):
        ft = decomp2.loc[ticker, 'Fund Type'] if 'Fund Type' in decomp2.columns else 'ETF'
        label.set_color('#2196F3' if ft == 'MutualFund' else '#FF9800')
    ax.set_ylabel('Contribution to Tracking Difference (%)', fontsize=11)
    ax.set_title('Tracking Difference Decomposition by Fund\nOrange labels = ETF | Blue labels = Mutual Fund', fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', fontsize=9)
    plt.tight_layout()
    plt.savefig('outputs/chart3_decomposition_stacked.png', dpi=150)
    plt.close()
print("  ✓ Saved chart3_decomposition_stacked.png")

# ── CHART 4: ETF vs Mutual Fund TE Comparison (same category) ───────────────
print("Generating Chart 4...")
pairs = [
    ('SPY',   'SWPPX', 'S&P 500'),
    ('VOO',   'VFIAX', 'S&P 500'),
    ('IVV',   'FXAIX', 'S&P 500'),
    ('VTI',   'VTSAX', 'Total Market'),
    ('EFA',   'VTMGX', 'Developed Intl'),
    ('EEM',   'VEMAX', 'Emerging Mkt'),
    ('BND',   'VBTLX', 'Total Bond'),
    ('HYG',   'VWEHX', 'High Yield'),
    ('XLK',   'FSPTX', 'Technology'),
    ('XLE',   'FSENX', 'Energy'),
    ('XLF',   'FIDSX', 'Financials'),
]
with plt.style.context(style):
    fig, ax = plt.subplots(figsize=(13, 7))
    x = np.arange(len(pairs))
    width = 0.35
    etf_te = [summary.loc[e, 'Tracking Error (Ann.)'] for e, m, _ in pairs]
    mf_te  = [summary.loc[m, 'Tracking Error (Ann.)'] for e, m, _ in pairs]
    bars1 = ax.bar(x - width/2, etf_te, width, label='ETF',         color='#FF9800', edgecolor='white')
    bars2 = ax.bar(x + width/2, mf_te,  width, label='Mutual Fund', color='#2196F3', edgecolor='white')
    ax.set_xticks(x)
    labels = [f"{e}\nvs\n{m}\n({cat})" for e, m, cat in pairs]
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel('Annualized Tracking Error (%)', fontsize=11)
    ax.set_title('ETF vs Mutual Fund Tracking Error — Same Category', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig('outputs/chart4_etf_vs_mf_te.png', dpi=150)
    plt.close()
print("  ✓ Saved chart4_etf_vs_mf_te.png")

# ── CHART 5: Rolling TE vs VIX ───────────────────────────────────────────────
print("Generating Chart 5 (downloading data)...")
tickers = ['SPY', 'VFIAX', 'EEM', 'VEMAX', 'HYG', 'VWEHX', '^GSPC', 'VWO', 'JNK', '^VIX']
raw = yf.download(tickers, start='2011-06-01', end='2026-02-20', auto_adjust=True)
p2  = raw['Close'].ffill()
if isinstance(p2.columns, pd.MultiIndex):
    p2.columns = p2.columns.get_level_values(0)
r2 = p2.pct_change(fill_method=None)

pairs_rolling = [
    ('SPY',   '^GSPC', 'SPY (ETF)',   '#FF9800'),
    ('VFIAX', '^GSPC', 'VFIAX (MF)',  '#2196F3'),
    ('EEM',   'VWO',   'EEM (ETF)',   '#e74c3c'),
    ('VEMAX', 'VWO',   'VEMAX (MF)',  '#3498db'),
]
with plt.style.context(style):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
    for etf, bench, label, color in pairs_rolling:
        if etf in r2.columns and bench in r2.columns:
            diff = (r2[etf] - r2[bench]).dropna()
            rolling = diff.rolling(63).std() * np.sqrt(252) * 100
            ax1.plot(rolling.index, rolling, label=label, color=color, linewidth=1.2)
    ax1.set_ylabel('Rolling 63-day TE (%)', fontsize=11)
    ax1.set_title('Rolling Tracking Error: ETF vs Mutual Fund\nwith VIX Overlay', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=9)
    for date, label in [('2020-03-16', 'COVID Crash'), ('2022-01-01', '2022 Rate Hikes')]:
        ax1.axvline(pd.Timestamp(date), color='gray', linestyle=':', linewidth=1)
        ax1.text(pd.Timestamp(date), ax1.get_ylim()[1]*0.85, label, fontsize=7, color='gray')
    if '^VIX' in p2.columns:
        ax2.plot(p2.index, p2['^VIX'], color='purple', linewidth=1, label='VIX')
        ax2.fill_between(p2.index, p2['^VIX'], alpha=0.2, color='purple')
        ax2.set_ylabel('VIX', fontsize=11)
        ax2.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig('outputs/chart5_rolling_te_vs_vix.png', dpi=150)
    plt.close()
print("  ✓ Saved chart5_rolling_te_vs_vix.png")

print("\n✓ Phase 4 Complete — all charts saved to outputs/")
print("✓ Run 05_regression.py next")