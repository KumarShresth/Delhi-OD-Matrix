"""Route x time-band expansion weights (shared by the estimator and the diagnostics)."""
import numpy as np


def expansion(M, dt, lam_r, lam_t, eps, cmult, alpha=2.0, cap=8.0):
    e = M["dt"][dt]; S, Sm, V, nd = e["S"], e["Sm"], M["V"], e["ndays"]; C = e["control"] * cmult
    rho_b = S.sum(0) / np.maximum(V.sum(0), 1)
    q = (S * nd + alpha) / (nd * V + alpha / np.maximum(rho_b, 1e-9))     # gamma-Poisson shrunk tickets per stop-visit
    shat = np.where(V > 0, q * V, S)
    dem = np.where(V > 0, shat ** (1 - lam_r) * np.maximum(rho_b[None, :] * V, 1e-9) ** lam_r, S)
    dem = dem * np.exp(eps)[:, None]
    tot_b = S.sum(0)
    dem = dem / np.maximum(dem.sum(0), 1e-9)[None, :] * tot_b[None, :]
    rho_g = S.sum() / V.sum()
    beta = tot_b ** (1 - lam_t) * np.maximum(rho_g * V.sum(0), 1e-9) ** lam_t
    beta = beta / beta.sum() * tot_b.sum()
    dem = dem / np.maximum(tot_b, 1e-9)[None, :] * beta[None, :]
    dem = dem * C / dem.sum()
    W = np.divide(dem, Sm, out=np.zeros_like(dem), where=Sm > 0)
    W = np.minimum(W, cap * C / Sm.sum())
    W *= C / (W * Sm).sum()
    return W
