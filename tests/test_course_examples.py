"""The engine must reproduce the QARM II slides' numerical examples. Run: python -m pytest tests -q"""
import numpy as np
import cvxpy as cp
from src.engine import qp, risk_contributions

C4 = np.array([[1, .1, .4, .5], [.1, 1, .7, .4], [.4, .7, 1, .8], [.5, .4, .8, 1]])
S4 = C4 * np.outer([.15, .20, .25, .30], [.15, .20, .25, .30])
MU4 = np.array([.05, .06, .08, .06])


def _target_vol(S, mu, target, **kw):
    lo, hi = 0.0, 50.0
    x = None
    for _ in range(80):
        g = (lo + hi) / 2
        y = qp(S, g * mu, A=np.ones((1, len(mu))), B=np.array([1.0]), **kw)
        if y is None:
            hi = g
            continue
        x = y
        lo, hi = (g, hi) if np.sqrt(y @ S @ y) < target else (lo, g)
    return x


def test_ln3_example12_turnover():
    x0 = np.array([.30, .45, .15, .10])
    kw = dict(lb=np.zeros(4), ub=np.ones(4), x0=x0)
    for tau, exp in [(.10, [35, 45, 15, 5]), (.25, [36.40, 42.50, 21.10, 0]), (.50, [42.34, 30, 27.66, 0])]:
        x = _target_vol(S4, MU4, .15, tau=tau, **kw)
        assert np.allclose(x * 100, exp, atol=0.02)


def test_ln6_example8_risk_decomposition():
    S = np.array([[1, .8, .5], [.8, 1, .3], [.5, .3, 1]]) * np.outer([.3, .2, .15], [.3, .2, .15])
    _, _, rcs = risk_contributions(np.array([.5, .2, .3]), S)
    assert np.allclose(rcs * 100, [70.43, 15.93, 13.64], atol=0.01)


def test_ln2_example3_sigma_problem():
    b = np.array([.6, .4, .2, -.2])
    L = np.linalg.cholesky(S4)
    x = cp.Variable(4)
    cp.Problem(cp.Maximize((x - b) @ MU4), [cp.sum(x) == 1, x >= np.array([0, 0, 0, -.2]), x <= .5,
                                           cp.norm(L.T @ (x - b)) <= .0354]).solve()
    assert np.allclose(x.value * 100, [49.51, 29.99, 40.50, -20.0], atol=0.05)


def test_ln3_example5_volatility_target():
    S = np.full((3, 3), .8); np.fill_diagonal(S, 1); S = S * np.outer([.2, .21, .1], [.2, .21, .1])
    mu = np.array([.08, .08, .05])
    x = _target_vol(S, mu, .15)
    slide = np.array([.376, .209, .415])           # flat optimum: same return and volatility as the slide
    assert abs(x @ mu - slide @ mu) < 1e-4 and abs(np.sqrt(x @ S @ x) - np.sqrt(slide @ S @ slide)) < 1e-3
