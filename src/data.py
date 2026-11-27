"""Data layer: download (optional), monthly returns, commodity volatility, volatility regimes.

Run `python -m src.data` to rebuild data/processed from data/raw.
Run `python -m src.data --download` to refresh data/raw from Yahoo Finance first."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from .config import ASSETS, RISK_FREE, FUTURES, SAMPLE_START, SAMPLE_END

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC = ROOT / 'data' / 'raw', ROOT / 'data' / 'processed'


def download():
    import yfinance as yf
    RAW.mkdir(parents=True, exist_ok=True)
    yf.download(ASSETS + [RISK_FREE], start='2000-01-01', auto_adjust=True,
                progress=False)['Close'].to_csv(RAW / 'universe_raw.csv')
    yf.download(list(FUTURES.values()), start='2000-01-01', auto_adjust=True,
                progress=False)['Close'].to_csv(RAW / 'commo_raw.csv')


def monthly_realised_vol(prices):
    """Annualised realised volatility of each month from daily log returns of front-month futures.
    The 0.1% most extreme daily moves are clipped to neutralise roll jumps."""
    p = prices.dropna()
    p = p[p > 0]
    r = np.log(p).diff().dropna()
    r = r.clip(r.quantile(.001), r.quantile(.999))
    return np.sqrt(r.pow(2).resample('ME').sum() * 12)


def regimes(vol, burn=36):
    """'volatile' if this month's vol is above the median of all past months (>= 3 years), else 'calm'.
    The signal observed at the end of month t is used for month t+1 (no look-ahead)."""
    med = vol.expanding(burn).median()
    reg = pd.Series(np.where(vol > med, 'volatile', 'calm'), index=vol.index)[med.notna()]
    return reg.shift(1).dropna()


def build():
    PROC.mkdir(parents=True, exist_ok=True)
    px = pd.read_csv(RAW / 'universe_raw.csv', index_col=0, parse_dates=True)
    m = px.resample('ME').last()
    ret = m[ASSETS].pct_change().loc[SAMPLE_START:SAMPLE_END].dropna()
    rf = m[RISK_FREE].pct_change().reindex(ret.index).rename('rf')
    fx = pd.read_csv(RAW / 'commo_raw.csv', index_col=0, parse_dates=True)
    vol = pd.DataFrame({c: monthly_realised_vol(fx[t]) for c, t in FUTURES.items()})
    vol = vol.loc[:SAMPLE_END]
    reg = pd.DataFrame({c: regimes(vol[c].dropna()) for c in FUTURES})
    ret.to_csv(PROC / 'returns.csv')
    rf.to_csv(PROC / 'risk_free.csv')
    vol.to_csv(PROC / 'commodity_vol.csv')
    reg.to_csv(PROC / 'regimes.csv')
    return ret, rf, vol, reg


def load():
    """Load processed data (build it first if missing)."""
    if not (PROC / 'returns.csv').exists():
        build()
    ret = pd.read_csv(PROC / 'returns.csv', index_col=0, parse_dates=True)
    rf = pd.read_csv(PROC / 'risk_free.csv', index_col=0, parse_dates=True).iloc[:, 0]
    vol = pd.read_csv(PROC / 'commodity_vol.csv', index_col=0, parse_dates=True)
    reg = pd.read_csv(PROC / 'regimes.csv', index_col=0, parse_dates=True)
    return ret, rf, vol, reg


if __name__ == '__main__':
    if '--download' in sys.argv:
        download()
    r, _, v, g = build()
    print(f'returns {r.shape} {r.index[0].date()} -> {r.index[-1].date()} | vol {v.shape} | regimes {g.shape}')
