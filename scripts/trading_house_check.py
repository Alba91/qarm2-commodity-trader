"""Outside check of the bonus assumption: do trading-house profits rise with commodity volatility?

Correlates (in logs) yearly trading-house profits with the average realised volatility of the commodities
they trade. Logic and sources: src/outside_check.py. The app shows the same check (tab 2).

Run: python -m scripts.trading_house_check
"""
import pandas as pd

from src.outside_check import ROOT, correlations


def main():
    vol = pd.read_csv(ROOT / 'data/processed/commodity_vol.csv', index_col=0, parse_dates=True)
    print(correlations(vol).to_string(index=False))


if __name__ == '__main__':
    main()
