"""Estimation: Ledoit-Wolf shrinkage (LN3), bonus series, expected bonus by regime, covariance with bonus."""
import numpy as np
import pandas as pd


def ledoit_wolf_cc(X):
    """Ledoit & Wolf (2004) shrinkage towards the constant-correlation target (LN3).
    X: T x N returns. Returns (Sigma_hat, delta)."""
    X = np.asarray(X, float)
    T, N = X.shape
    Xc = X - X.mean(0)
    S = Xc.T @ Xc / T
    sd = np.sqrt(np.diag(S))
    R = S / np.outer(sd, sd)
    rbar = (R.sum() - N) / (N * (N - 1))
    F = rbar * np.outer(sd, sd)
    np.fill_diagonal(F, np.diag(S))
    Y = Xc ** 2
    pi_mat = Y.T @ Y / T - S ** 2
    term = (Xc ** 3).T @ Xc / T - np.diag(S)[:, None] * S
    rho_off = 0.0
    for i in range(N):
        for j in range(N):
            if i != j:
                rho_off += rbar / 2 * (np.sqrt(S[j, j] / S[i, i]) * term[i, j]
                                       + np.sqrt(S[i, i] / S[j, j]) * term[j, i])
    kappa = (pi_mat.sum() - (np.trace(pi_mat) + rho_off)) / ((F - S) ** 2).sum()
    delta = max(0.0, min(1.0, kappa / T))
    return delta * F + (1 - delta) * S, delta


def bonus_returns(vol, beta=1.0):
    """Monthly change of the (log) bonus: the bonus is assumed proportional to the commodity's
    average realised volatility over the last 12 months, with elasticity beta (= 1)."""
    v = vol.where(vol > 0)
    return beta * np.log(v.rolling(12, min_periods=12).mean()).diff()


def bonus_scale(vol, reg, regime):
    """Expected bonus in the current regime relative to the average bonus, using past data only:
    E[avg vol over the next 12 months | regime] / E[avg vol over the next 12 months]."""
    fwd = vol.where(vol > 0).rolling(12).mean().shift(-12)
    df = pd.DataFrame({'f': fwd, 'g': reg}).dropna()
    if len(df) < 24 or (df.g == regime).sum() < 12:
        return 1.0
    return float(df.f[df.g == regime].mean() / df.f.mean())


def extended_matrix(log_returns, bonus):
    """M (10 x 10): the 9 assets (Ledoit-Wolf, annualised) + the bonus.
    Bonus row: covariances of 12-month asset log returns with 12-month bonus changes (the bonus is
    paid yearly), shrunk towards zero with the Ledoit-Wolf intensity. Returns (M, delta)."""
    ok0 = bonus.notna()
    lr, b = log_returns[ok0], bonus[ok0]
    S, d = ledoit_wolf_cc(lr.values)
    S *= 12
    A12, B12 = lr.rolling(12).sum(), b.rolling(12).sum()
    ok = A12.notna().all(axis=1) & B12.notna()
    Ac = (A12[ok] - A12[ok].mean()).values
    Bc = (B12[ok] - B12[ok].mean()).values
    n = S.shape[0]
    M = np.zeros((n + 1, n + 1))
    M[:n, :n] = S
    M[:n, n] = M[n, :n] = (1 - d) * Ac.T @ Bc / ok.sum()
    M[n, n] = Bc @ Bc / ok.sum()
    return M, d


def annual_bonus_change(vol):
    """Calendar-year change (%) of the average realised volatility = bonus proxy change."""
    v = vol.where(vol > 0).resample('YE').mean()
    out = (v / v.shift(1) - 1) * 100
    out.index = out.index.year
    return out


def hedge_r2(M, keep):
    """Share of the bonus variance explained by the investable assets `keep` (indices), read from M:
    R2 = s' S^-1 s / sigma_B^2, with S the asset covariance block and s the asset-bonus covariances.
    This is the R2 of the regression of the bonus on the assets implied by the model's own estimates."""
    n = M.shape[0] - 1
    S, s = M[np.ix_(keep, keep)], M[keep, n]
    return float(s @ np.linalg.solve(S, s) / M[n, n])
