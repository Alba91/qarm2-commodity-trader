"""Course engine, written as in the QARM II slides.

LN3  QP form:   x* = argmin 1/2 x'Qx - x'R   s.t.  Ax = B,  Cx <= D,  x- <= x <= x+
LN3  turnover (Scherer 2007): x = x0 + dx+ - dx-,  sum(dx+ + dx-) <= tau+
LN2  tracking error (sigma-problem): sqrt((x - b)' Sigma (x - b)) <= sigma*
LN4  implied premia: pi = SR * Sigma b / sqrt(b' Sigma b),  gamma = sqrt(b' Sigma b) / SR
LN3  Michaud resampling
LN5  risk contributions, ERC portfolio
LN6  Gaussian expected shortfall and its risk contributions
"""
import numpy as np
import cvxpy as cp
from scipy.stats import norm


def qp(Q, R, A=None, B=None, C=None, D=None, lb=None, ub=None,
       te=None, Sigma_te=None, bench=None, x0=None, tau=None):
    n = len(R)
    x = cp.Variable(n)
    cons = []
    if A is not None:
        cons.append(A @ x == B)
    if C is not None:
        cons.append(C @ x <= D)
    if lb is not None:
        cons.append(x >= lb)
    if ub is not None:
        cons.append(x <= ub)
    if te is not None:
        k = Sigma_te.shape[0]
        L = np.linalg.cholesky(Sigma_te + 1e-12 * np.eye(k))
        cons.append(cp.norm(L.T @ (x[:k] - bench)) <= te)
    if tau is not None:
        dp, dm = cp.Variable(n, nonneg=True), cp.Variable(n, nonneg=True)
        cons += [x == x0 + dp - dm, cp.sum(dp) + cp.sum(dm) <= tau]
    Qs = (Q + Q.T) / 2 + 1e-12 * np.eye(n)
    prob = cp.Problem(cp.Minimize(0.5 * cp.quad_form(x, cp.psd_wrap(Qs)) - R @ x), cons)
    try:
        prob.solve(solver=cp.CLARABEL)
    except cp.SolverError:
        return None
    if prob.status not in ('optimal', 'optimal_inaccurate'):
        return None
    return np.asarray(x.value).ravel()


def implied_premia(Sigma, b, sr):
    s = np.sqrt(b @ Sigma @ b)
    return sr * Sigma @ b / s, s / sr


def tracking_error(x, b, Sigma):
    d = x - b
    return float(np.sqrt(d @ Sigma @ d))


def risk_contributions(w, S):
    """LN5: marginal risks MR_i, risk contributions RC_i and relative contributions RC*_i (volatility)."""
    sig = np.sqrt(w @ S @ w)
    mr = S @ w / sig
    return mr, w * mr, w * mr / sig


def gaussian_es(w, S, mu, alpha=0.95):
    """LN6: ES_alpha = -w'mu + sigma(w) * phi(Phi^-1(alpha)) / (1 - alpha), with risk contributions."""
    sig = np.sqrt(w @ S @ w)
    k = norm.pdf(norm.ppf(alpha)) / (1 - alpha)
    es = -w @ mu + k * sig
    rc = w * (-mu + k * (S @ w) / sig)
    return float(es), rc


def erc(S):
    """LN5 equal-risk-contribution portfolio (Roncalli): min 1/2 y'Sy - sum log y, then rescale."""
    n = S.shape[0]
    y = cp.Variable(n, pos=True)
    cp.Problem(cp.Minimize(0.5 * cp.quad_form(y, cp.psd_wrap(S)) - cp.sum(cp.log(y)))).solve(solver=cp.CLARABEL)
    return y.value / y.value.sum()


def michaud(solve_fn, mean, cov, T, draws=200, seed=0):
    """LN3 resampling: simulate T iid normal observations with the estimated mean and covariance,
    re-estimate and re-optimise, repeat, average the optimal weights."""
    rng = np.random.default_rng(seed)
    W = [w for w in (solve_fn(rng.multivariate_normal(mean, cov, T)) for _ in range(draws)) if w is not None]
    W = np.array(W)
    return W.mean(0), W
