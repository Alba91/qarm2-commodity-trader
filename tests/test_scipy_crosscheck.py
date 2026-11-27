"""Cross-check of the course engine (cvxpy) with scipy.optimize.minimize, the solver used in the labs.

The trader's problem on z = (x, h) with the bonus weight fixed at h is the same as the problem on x alone
    min_x 1/2 x' Sigma x - x' (gamma * pi - h * sigma_B)
(LN3 gamma-problem, expanded). We solve it here with SLSQP as in the labs and compare the weights.
Run: python -m pytest tests -q"""
import numpy as np
import pytest
from scipy.optimize import minimize

from src.config import ASSETS, N, ASSET_CLASSES, CLASS_BOUNDS, MAX_WEIGHT, EXCLUDE, PRESETS, \
    SHARPE_BENCHMARK, client_benchmark
from src.data import load
from src.engine import implied_premia
from src.estimation import bonus_returns, bonus_scale, extended_matrix
from src.model import optimise, hedgeability


def lab_style_solution(M, commodity, h, te):
    """Same problem written the way the labs do it: scipy.optimize.minimize with SLSQP."""
    S, sB = M[:N, :N], M[:N, N]
    b = client_benchmark(commodity)
    pi, gamma = implied_premia(S, b, SHARPE_BENCHMARK)
    q = gamma * pi - h * sB

    def fun(x):
        return 0.5 * x @ S @ x - x @ q

    def jac(x):
        return S @ x - q

    cons = [{'type': 'eq', 'fun': lambda x: np.sum(x) - 1.0, 'jac': lambda x: np.ones(N)},
            {'type': 'ineq', 'fun': lambda x: te ** 2 - (x - b) @ S @ (x - b),
             'jac': lambda x: -2 * S @ (x - b)}]
    for name, idx in ASSET_CLASSES.items():
        lo, hi = CLASS_BOUNDS[name]
        e = np.zeros(N); e[idx] = 1.0
        cons += [{'type': 'ineq', 'fun': lambda x, e=e, hi=hi: hi - e @ x, 'jac': lambda x, e=e: -e},
                 {'type': 'ineq', 'fun': lambda x, e=e, lo=lo: e @ x - lo, 'jac': lambda x, e=e: e}]
    bounds = [(0.0, 0.0) if a in EXCLUDE[commodity] else (0.0, MAX_WEIGHT) for a in ASSETS]
    res = minimize(fun, b, jac=jac, method='SLSQP', bounds=bounds, constraints=cons,
                   options={'ftol': 1e-14, 'maxiter': 2000})
    assert res.success, res.message
    return res.x


@pytest.mark.parametrize('commodity', ['WTI crude oil', 'Gold', 'Copper'])
def test_same_portfolio_as_scipy(commodity):
    ret, rf, vol, reg = load()
    lr = np.log1p(ret)
    b = bonus_returns(vol[commodity]).reindex(ret.index)
    M, _ = extended_matrix(lr, b)
    regime = reg[commodity].dropna().iloc[-1]
    W, B = PRESETS['Confirmed']
    h = B * bonus_scale(vol[commodity], reg[commodity], regime) / W
    x_engine = optimise(M, commodity, h, te=0.03)
    x_lab = lab_style_solution(M, commodity, h, te=0.03)
    assert np.max(np.abs(x_engine - x_lab)) * 100 < 0.1          # within 0.1 percentage point


def test_unhedgeable_bonus_stays_on_benchmark():
    """Natural gas: markets explain too little of the bonus (R2 below the threshold) -> benchmark."""
    ret, rf, vol, reg = load()
    c = 'Natural gas'
    b = bonus_returns(vol[c]).reindex(ret.index)
    M, _ = extended_matrix(np.log1p(ret), b)
    r2, hedge = hedgeability(M, c)
    assert not hedge
    x = optimise(M, c, 1.0, te=0.03, hedge=hedge)
    assert np.allclose(x, client_benchmark(c), atol=1e-4)
