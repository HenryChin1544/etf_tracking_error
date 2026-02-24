import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import os

os.makedirs('outputs', exist_ok=True)
style = 'seaborn-v0_8-whitegrid'

print("=" * 50)
print("PHASE 5: Regression & Predictive Modeling")
print("=" * 50)

summary = pd.read_csv('data/summary_metrics.csv', index_col=0)

# ── Feature Data ─────────────────────────────────────────────────────────────
features = {
    # ticker: [expense_ratio, aum_bn, num_holdings, is_bond, is_active, bid_ask_spread]
    'SPY':   [0.0945, 520,  503,  0, 0, 0.01],
    'IVV':   [0.03,   480,  503,  0, 0, 0.01],
    'VOO':   [0.03,   440,  503,  0, 0, 0.01],
    'QQQ':   [0.20,   220,  101,  0, 0, 0.02],
    'VTI':   [0.03,   380,  3800, 0, 0, 0.01],
    'EFA':   [0.32,   50,   800,  0, 0, 0.03],
    'EEM':   [0.68,   25,   1200, 0, 0, 0.04],
    'BND':   [0.03,   100,  10000,1, 0, 0.02],
    'LQD':   [0.14,   35,   2500, 1, 0, 0.03],
    'HYG':   [0.48,   20,   1200, 1, 0, 0.04],
    'TLT':   [0.15,   18,   40,   1, 0, 0.02],
    'GLD':   [0.40,   55,   1,    0, 0, 0.02],
    'XLK':   [0.09,   65,   67,   0, 0, 0.01],
    'XLE':   [0.09,   30,   23,   0, 0, 0.02],
    'XLF':   [0.09,   40,   73,   0, 0, 0.01],
    # Mutual funds
    'VFIAX': [0.04,   500,  503,  0, 0, 0.00],
    'FXAIX': [0.015,  450,  503,  0, 0, 0.00],
    'SWPPX': [0.02,   80,   503,  0, 0, 0.00],
    'VTSAX': [0.04,   350,  3800, 0, 0, 0.00],
    'FSKAX': [0.015,  60,   3800, 0, 0, 0.00],
    'VTMGX': [0.07,   120,  800,  0, 0, 0.00],
    'VEMAX': [0.14,   80,   1200, 0, 0, 0.00],
    'VBTLX': [0.05,   90,   10000,1, 0, 0.00],
    'FBNDX': [0.45,   5,    500,  1, 0, 0.00],
    'VWEHX': [0.23,   10,   500,  1, 0, 0.00],
    'VUSTX': [0.20,   8,    40,   1, 0, 0.00],
    'FSPTX': [0.70,   12,   67,   0, 1, 0.00],
    'FSENX': [0.70,   2,    23,   0, 1, 0.00],
    'FIDSX': [0.70,   2,    73,   0, 1, 0.00],
    'AGTHX': [0.63,   140,  300,  0, 1, 0.00],
}

cols = ['expense_ratio', 'aum_bn', 'num_holdings', 'is_bond', 'is_active', 'bid_ask_spread']
df = pd.DataFrame(features, index=cols).T
df['fund_type'] = summary['Fund Type']
df['te'] = summary['Tracking Error (Ann.)']
df = df.dropna(subset=['te'])

# Log transform skewed features
df['log_aum']      = np.log(df['aum_bn'].astype(float) + 1)
df['log_holdings'] = np.log(df['num_holdings'].astype(float) + 1)

# ── OLS Regression ────────────────────────────────────────────────────────────
print("\nRunning OLS Regression...")
X_cols = ['expense_ratio', 'log_aum', 'log_holdings', 'is_bond', 'is_active', 'bid_ask_spread']
X = df[X_cols].astype(float)
y = df['te'].astype(float)
X_const = sm.add_constant(X)
model = sm.OLS(y, X_const).fit()
print("\n=== OLS RESULTS ===")
print(model.summary())

# Chart 5: OLS Coefficients
with plt.style.context(style):
    fig, ax = plt.subplots(figsize=(10, 6))
    coefs = model.params.drop('const')
    errs  = model.bse.drop('const')
    colors = ['#e74c3c' if c > 0 else '#2ecc71' for c in coefs]
    ax.barh(coefs.index, coefs.values, xerr=errs.values, color=colors,
            edgecolor='white', capsize=4)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel('Coefficient Value', fontsize=11)
    ax.set_title('OLS Regression Coefficients\n(Predicting Annualized Tracking Error)', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('outputs/chart6_regression_coefficients.png', dpi=150)
    plt.close()
print("\n  ✓ Saved chart6_regression_coefficients.png")

# ── Random Forest ─────────────────────────────────────────────────────────────
print("\nRunning Random Forest...")
X_rf = df[X_cols].astype(float)
y_rf = df['te'].astype(float)
X_train, X_test, y_train, y_test = train_test_split(X_rf, y_rf, test_size=0.25, random_state=42)
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
r2 = rf.score(X_test, y_test)
print(f"\n  Out-of-Sample R²: {r2:.3f}")

# Chart 6: Feature Importance
with plt.style.context(style):
    fig, ax = plt.subplots(figsize=(9, 5))
    importance = pd.Series(rf.feature_importances_, index=X_cols).sort_values()
    importance.plot(kind='barh', ax=ax, color='#3498db', edgecolor='white')
    ax.set_xlabel('Feature Importance', fontsize=11)
    ax.set_title('Random Forest Feature Importance\n(Predicting Tracking Error)', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('outputs/chart7_feature_importance.png', dpi=150)
    plt.close()
print("  ✓ Saved chart7_feature_importance.png")

print("\n✓ Phase 5 Complete — project is finished!")
print("✓ Check your outputs/ folder for all 7 charts")