"""Project configuration: universe, benchmark, constraints, client presets."""
import numpy as np

# ---- Universe (9 standard asset classes, USD ETFs) -------------------------------------------
ASSETS = ['SPY', 'EFA', 'EEM', 'IEF', 'LQD', 'HYG', 'VNQ', 'GLD', 'DBC']
ASSET_NAMES = {
    'SPY': 'US equities', 'EFA': 'Developed ex-US equities', 'EEM': 'Emerging equities',
    'IEF': 'US Treasuries 7-10y', 'LQD': 'Investment-grade credit', 'HYG': 'High yield',
    'VNQ': 'Listed real estate', 'GLD': 'Gold', 'DBC': 'Broad commodities',
}
RISK_FREE = 'BIL'                       # 1-3 month T-bills ETF, used as the risk-free rate
N = len(ASSETS)

# Bank's standard balanced portfolio (before exclusions)
BENCHMARK = np.array([.30, .15, .05, .20, .10, .05, .05, .05, .05])

# ---- Constraints (LN3) -----------------------------------------------------------------------
MAX_WEIGHT = 0.40
ASSET_CLASSES = {'Equities': [0, 1, 2], 'Bonds': [3, 4, 5], 'Real assets': [6, 7, 8]}
CLASS_BOUNDS = {'Equities': (0.30, 0.70), 'Bonds': (0.15, 0.60), 'Real assets': (0.00, 0.25)}
TURNOVER_MAX = 0.10                     # per monthly rebalancing (backtest)
SHARPE_BENCHMARK = 0.30                 # LN4 implied premia

# ---- Hedgeability rule -----------------------------------------------------------------------
# R2 = share of the bonus variance explained by the investable assets in the model:
#   R2 = sigma_B' Sigma^-1 sigma_B / sigma_B^2   (regression of the bonus on the assets).
# Below this threshold the bonus is treated as unhedgeable with markets (its covariances with the
# assets are set to zero) and the recommendation stays on the benchmark.
HEDGE_R2_MIN = 0.15

# ---- Commodities: futures used to measure the volatility that drives the bonus ---------------
FUTURES = {
    'WTI crude oil': 'CL=F', 'Brent crude oil': 'BZ=F', 'Natural gas': 'NG=F', 'Gold': 'GC=F',
    'Silver': 'SI=F', 'Copper': 'HG=F', 'Wheat': 'ZW=F', 'Corn': 'ZC=F', 'Soybeans': 'ZS=F',
    'Coffee': 'KC=F', 'Sugar': 'SB=F', 'Cocoa': 'CC=F', 'Cotton': 'CT=F',
}
COMMODITIES = list(FUTURES)

# Compliance rule: no asset containing the commodity the client trades.
# DBC's prospectus (Aug 2025, amended 10 Nov 2025) lists all 13 commodities among its index
# commodities (incl. cocoa, coffee, cotton) -> excluded for everyone. GLD is also excluded for gold traders.
EXCLUDE = {c: ['DBC'] for c in COMMODITIES}
EXCLUDE['Gold'] = ['DBC', 'GLD']

# ---- Client presets (wealth, average bonus, USD) ---------------------------------------------
PRESETS = {
    'Senior': (3_000_000, 750_000),
    'Confirmed': (1_000_000, 700_000),
    'Junior': (300_000, 510_000),
}

SAMPLE_START, SAMPLE_END = '2007-06-30', '2026-10-31'


def client_benchmark(commodity):
    """Benchmark with the client's excluded assets removed and the rest rescaled."""
    b = BENCHMARK.copy()
    for a in EXCLUDE[commodity]:
        b[ASSETS.index(a)] = 0.0
    return b / b.sum()
