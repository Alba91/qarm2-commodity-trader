"""Client layer: the commodity trader's problem written with the course engine.

The bonus is a 10th 'asset' in z = (x, h) whose weight h = expected bonus / wealth is fixed by an
equality constraint (LN3 standard constraints). Expanding the course QP gives
    1/2 z'Mz - z'R  =  1/2 x'Sigma x - x'(gamma*pi - h*sigma_B) + constant,
so the bonus adds one linear term: assets that co-move negatively with the bonus get a higher weight.
"""
import numpy as np
from .config import (ASSETS, N, ASSET_CLASSES, CLASS_BOUNDS, MAX_WEIGHT, EXCLUDE,
                     SHARPE_BENCHMARK, HEDGE_R2_MIN, client_benchmark)
from .engine import qp, implied_premia, michaud
from .estimation import ledoit_wolf_cc, hedge_r2


def constraints(commodity, h):
    """A z = B: financial weights sum to 1, bonus weight = h, excluded assets = 0.
    C z <= D: asset-class bounds. Bounds: 0 <= x <= MAX_WEIGHT, bonus fixed at h."""
    A, B = [np.r_[np.ones(N), 0.0]], [1.0]
    A.append(np.r_[np.zeros(N), 1.0]); B.append(h)
    for a in EXCLUDE[commodity]:
        e = np.zeros(N + 1); e[ASSETS.index(a)] = 1.0
        A.append(e); B.append(0.0)
    C, D = [], []
    for name, idx in ASSET_CLASSES.items():
        lo, hi = CLASS_BOUNDS[name]
        e = np.zeros(N + 1); e[idx] = 1.0
        C += [e, -e]; D += [hi, -lo]
    lb = np.r_[np.zeros(N), h]
    ub = np.r_[np.full(N, MAX_WEIGHT), h]
    return np.array(A), np.array(B), np.array(C), np.array(D), lb, ub


def hedgeability(M, commodity):
    """(R2, hedgeable): how much of the bonus the investable assets explain, and whether it passes
    the HEDGE_R2_MIN threshold."""
    keep = [i for i, a in enumerate(ASSETS) if a not in EXCLUDE[commodity]]
    r2 = hedge_r2(M, keep)
    return r2, r2 >= HEDGE_R2_MIN


def unhedged(M):
    """Same matrix with the bonus independent of the assets (covariances set to zero)."""
    M0 = M.copy()
    M0[:N, N] = M0[N, :N] = 0.0
    return M0


def optimise(M, commodity, h, te=0.03, x_prev=None, tau=None, hedge=True):
    """Course gamma-problem on (assets + bonus) with LN2 tracking-error and LN3 turnover constraints.
    With h = 0 and no binding constraint the solution is the client's benchmark (LN4 calibration).
    hedge=False: the bonus is treated as unhedgeable (no covariance with the assets), so the bonus term
    drops out and the solution is the benchmark (or the closest feasible portfolio under turnover)."""
    if not hedge:
        M = unhedged(M)
    b = client_benchmark(commodity)
    S = M[:N, :N]
    pi, gamma = implied_premia(S, b, SHARPE_BENCHMARK)
    R = np.r_[gamma * pi, 0.0]
    A, B, C, D, lb, ub = constraints(commodity, h)
    x0 = None if x_prev is None else np.r_[x_prev, h]
    z = qp(M, R, A, B, C, D, lb, ub, te=te, Sigma_te=S, bench=b, x0=x0, tau=tau)
    if z is None and tau is not None:          # TE and turnover jointly infeasible: drop turnover once
        z = qp(M, R, A, B, C, D, lb, ub, te=te, Sigma_te=S, bench=b)
    if z is None:
        return b
    w = np.clip(z[:N], 0, None)
    return w / w.sum()


def resampled(M, commodity, h, te=0.03, T=233, draws=200, seed=0, hedge=True):
    """LN3 Michaud resampling on (assets + bonus): simulate T iid normal months with covariance M/12,
    re-estimate (Ledoit-Wolf + bonus row), re-optimise, average. Returns (mean weights, all draws)."""
    def solve(Z):
        S, d = ledoit_wolf_cc(Z[:, :N])
        Zc = Z - Z.mean(0)
        Mi = np.zeros_like(M)
        Mi[:N, :N] = S * 12
        Mi[:N, N] = Mi[N, :N] = (1 - d) * Zc[:, :N].T @ Zc[:, N] / len(Z) * 12
        Mi[N, N] = Zc[:, N] @ Zc[:, N] / len(Z) * 12
        return optimise(Mi, commodity, h, te, hedge=hedge)
    if not hedge:                               # nothing to resample: the answer is the benchmark
        b = client_benchmark(commodity)
        return b, np.tile(b, (draws, 1))
    return michaud(solve, np.zeros(N + 1), M / 12, T, draws, seed)


def free_markowitz(S, mu, gamma, long_only=True):
    """Unconstrained-by-mandate Markowitz (only budget and long-only): the textbook gamma-problem."""
    A, B = np.ones((1, len(mu))), np.array([1.0])
    lb = np.zeros(len(mu)) if long_only else None
    return qp(S, gamma * mu, A, B, lb=lb)


def total_wealth_weights(wealth, bonus):
    tot = wealth + bonus
    return wealth / tot, bonus / tot


def total_risk(x, M, wF, wB):
    """Volatility of total wealth (portfolio share wF in x, bonus share wB)."""
    y = np.r_[wF * x, wB]
    return float(np.sqrt(y @ M @ y))
