"""Precompute the walk-forward backtests used by the app (13 commodities x 3 presets, TE 3%).
Run from the repo root:  python -m scripts.precompute"""
import time
from pathlib import Path
import pandas as pd
from src.config import COMMODITIES, PRESETS
from src.data import load
from src.backtest import run, summary

OUT = Path(__file__).resolve().parents[1] / 'results'


def main(te=0.03):
    (OUT / 'backtests').mkdir(parents=True, exist_ok=True)
    ret, rf, vol, reg = load()
    rows = []
    for c in COMMODITIES:
        t0 = time.time()
        for p, (W, B) in PRESETS.items():
            bt = run(c, W, B, ret, vol, reg, te)
            bt.to_csv(OUT / 'backtests' / f'{c}__{p}.csv')
            s = summary(bt, rf, W, B)
            for metric in s.index:
                rows.append({'commodity': c, 'preset': p, 'metric': metric,
                             'benchmark': s.loc[metric, 'benchmark'], 'model': s.loc[metric, 'model']})
        print(f'{c}: {time.time() - t0:.0f}s', flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'backtest_summary.csv', index=False)


if __name__ == '__main__':
    main()
