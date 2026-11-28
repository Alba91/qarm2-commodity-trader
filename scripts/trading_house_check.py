"""Outside check of the bonus assumption: do trading-house profits rise with commodity volatility?

Trader bonuses are not public, but bonus pools follow profits, and trading houses publish theirs.
We correlate (in logs) yearly profits with the average realised volatility of the commodities they trade.

Data: data/external/trading_houses.csv (USD bn)
- Trafigura: net profit, fiscal year to 30 September (annual reports 2016, 2021, 2025).
- Glencore: Marketing Adjusted EBIT, calendar year (preliminary results 2016-2025).
- Vitol: net profit (private company; figures reported by Bloomberg and the FT), shown for reference only.

Run: python -m scripts.trading_house_check
"""
import numpy as np
import pandas as pd
from scipy import stats

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ENERGY_METALS = ['WTI crude oil', 'Brent crude oil', 'Natural gas', 'Copper', 'Silver']
OIL = ['WTI crude oil', 'Brent crude oil']


def yearly(vol, cols, fiscal_september=False):
    v = vol[cols].mean(axis=1)
    if fiscal_september:                       # Oct (t-1) .. Sep (t) -> year t
        return v.groupby((v.index + pd.offsets.MonthEnd(3)).year).mean()
    return v.groupby(v.index.year).mean()


def main():
    vol = pd.read_csv(ROOT / 'data/processed/commodity_vol.csv', index_col=0, parse_dates=True)
    p = pd.read_csv(ROOT / 'data/external/trading_houses.csv', index_col='year')
    cases = [('Trafigura net profit', p['trafigura_net_profit_usd_bn'], True),
             ('Glencore marketing EBIT', p['glencore_marketing_adj_ebit_usd_bn'], False)]
    rows = []
    for name, profit, fy in cases:
        for basket, cols in [('energy & metals', ENERGY_METALS), ('oil only', OIL)]:
            d = pd.DataFrame({'profit': profit, 'vol': yearly(vol, cols, fy)}).dropna()
            r, pval = stats.pearsonr(np.log(d['profit']), np.log(d['vol']))
            rows.append({'profits': name, 'volatility': basket, 'years': f'{d.index.min()}-{d.index.max()}',
                         'n': len(d), 'r (logs)': round(r, 2), 'p-value': round(pval, 2)})
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    main()
