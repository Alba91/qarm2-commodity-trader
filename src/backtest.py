"""Walk-forward backtest: each month, estimate with data available at that date only, optimise, hold."""
import numpy as np
import pandas as pd
from .config import client_benchmark, TURNOVER_MAX
from .estimation import bonus_returns, bonus_scale, extended_matrix
from .model import optimise, total_wealth_weights, hedgeability

COST = 0.001          # 10 bp per unit of turnover
MIN_HISTORY = 60      # months of data before the first decision


def run(commodity, wealth, avg_bonus, ret, vol, reg, te=0.03):
    """Returns a DataFrame indexed by month: model / benchmark returns, bonus change, regime, weights."""
    lr = np.log1p(ret)
    b = bonus_returns(vol[commodity]).reindex(ret.index)
    bench = client_benchmark(commodity)
    prev, rows = bench.copy(), []
    for t, d in enumerate(ret.index):
        g = reg[commodity].get(d)
        if t < MIN_HISTORY or not isinstance(g, str) or np.isnan(b.iloc[t]):
            continue
        past = ret.index[:t]
        M, _ = extended_matrix(lr.loc[past], b.loc[past])
        k = bonus_scale(vol[commodity].loc[:past[-1]], reg[commodity].loc[:past[-1]], g)
        r2, hedge = hedgeability(M, commodity)          # R2 rule, with data known at that date only
        w = optimise(M, commodity, avg_bonus * k / wealth, te, prev, TURNOVER_MAX, hedge=hedge)
        r = ret.iloc[t].values
        rows.append({'date': d, 'model': w @ r - COST * np.abs(w - prev).sum(), 'benchmark': bench @ r,
                     'bonus': b.iloc[t], 'regime': g, 'scale': k, 'r2': r2, 'hedged': hedge, **{f'w_{i}': v for i, v in enumerate(w)}})
        prev = w
    return pd.DataFrame(rows).set_index('date')


def summary(bt, rf, wealth, avg_bonus):
    """Portfolio and total-wealth statistics (12-month horizon for total wealth, as the bonus is yearly)."""
    wF, wB = total_wealth_weights(wealth, avg_bonus)
    b12 = np.exp(bt['bonus'].rolling(12).sum()) - 1
    out = {}
    for k in ['benchmark', 'model']:
        s = bt[k]
        ex = s - rf.reindex(s.index).values
        cum = (1 + s).cumprod()
        a12 = np.exp(np.log1p(s).rolling(12).sum()) - 1
        tw = (wF * a12 + wB * b12).dropna()
        out[k] = {
            'Return (%/yr)': s.mean() * 1200,
            'Volatility (%)': s.std() * np.sqrt(12) * 100,
            'Sharpe': ex.mean() / ex.std() * np.sqrt(12),
            'Max drawdown (%)': (cum / cum.cummax() - 1).min() * 100,
            'Total risk, 1y (%)': tw.std() * 100,
            'Total return / total risk': tw.mean() / tw.std(),
            'Worst 5% of 12m windows (%)': tw[tw <= tw.quantile(.05)].mean() * 100,
        }
    act = bt['model'] - bt['benchmark']
    out['model']['t-stat vs benchmark'] = act.mean() / act.std() * np.sqrt(len(act))
    w = bt.filter(like='w_').values
    out['model']['Turnover (%/month)'] = np.abs(np.diff(w, axis=0)).sum(1).mean() * 100
    return pd.DataFrame(out)
