"""Outside check of the bonus assumption: do trading-house profits rise with commodity volatility?

Trader bonuses are not public, but bonus pools follow profits, and trading houses publish theirs.
Data: data/external/trading_houses.csv (USD bn)
- Trafigura: net profit, fiscal year to 30 September (annual reports 2016, 2021, 2025).
- Glencore: Marketing Adjusted EBIT, calendar year (preliminary results 2016-2025).
- Vitol: net profit (private company; figures reported by Bloomberg and the FT), for reference only.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
ENERGY_METALS = ['WTI crude oil', 'Brent crude oil', 'Natural gas', 'Copper', 'Silver']
OIL = ['WTI crude oil', 'Brent crude oil']
HOUSES = [('Trafigura net profit', 'trafigura_net_profit_usd_bn', True),
          ('Glencore marketing EBIT', 'glencore_marketing_adj_ebit_usd_bn', False)]


def profits():
    return pd.read_csv(ROOT / 'data/external/trading_houses.csv', index_col='year')


def yearly_vol(vol, cols, fiscal_september=False):
    """Average realised volatility of a basket of commodities per calendar year (or fiscal year to Sep)."""
    v = vol[cols].mean(axis=1)
    if fiscal_september:                       # Oct (t-1) .. Sep (t) -> year t
        return v.groupby((v.index + pd.offsets.MonthEnd(3)).year).mean()
    return v.groupby(v.index.year).mean()


def pairs(vol):
    """Long table: house, year, profit (USD bn), energy & metals volatility (%)."""
    p = profits()
    out = []
    for name, col, fy in HOUSES:
        d = pd.DataFrame({'profit': p[col], 'vol': yearly_vol(vol, ENERGY_METALS, fy) * 100}).dropna()
        d['house'] = name
        out.append(d.rename_axis('year').reset_index())
    return pd.concat(out, ignore_index=True)


def correlations(vol):
    """Correlation (in logs) of yearly profits with energy & metals volatility and with oil volatility only."""
    p = profits()
    rows = []
    for name, col, fy in HOUSES:
        for basket, cols in [('energy & metals', ENERGY_METALS), ('oil only', OIL)]:
            d = pd.DataFrame({'profit': p[col], 'vol': yearly_vol(vol, cols, fy)}).dropna()
            r, pval = stats.pearsonr(np.log(d['profit']), np.log(d['vol']))
            rows.append({'profits': name, 'volatility': basket, 'years': f'{d.index.min()}-{d.index.max()}',
                         'n': len(d), 'r (logs)': round(r, 2), 'p-value': round(pval, 2)})
    return pd.DataFrame(rows)
