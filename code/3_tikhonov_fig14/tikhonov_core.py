"""
tikhonov_core.py - ReSpect-style Tikhonov inversion of G'(w), G''(w) for the relaxation spectrum,
on exactly the data, noise draws and success metric of the PINN noise study.
Written 2026-10-09 by Claude (Cowork session) for Bright Simeon. Independent implementation of the
method of Takeh & Shanbhag (2013, Appl. Rheol. 23, 24628; "ReSpect"); it is NOT the ReSpect code.

Model (same kernels as pinn_noise_core.build_kernels):
    G'(w_k)  = G_e + sum_j Kp[k,j]  H_j,     G''(w_k) = sum_j Kpp[k,j] H_j,    H_j = exp(h_j), G_e = exp(g)
Objective (relative residuals, as in ReSpect; matches the relative noise model):
    V(lam) = sum_k (G'_model/G'_k - 1)^2 + sum_k (G''_model/G''_k - 1)^2 + lam * sum_j (h_{j-1} - 2 h_j + h_{j+1})^2
Lambda choice, three rules:
    'lcurve'      maximum curvature of the log-log L-curve (rho = data residual norm, eta = roughness norm)
    'discrepancy' largest lambda whose RMS relative residual <= eta_noise (knows the noise level; eta=0 -> smallest lambda)
    'oracle'      best lambda chosen WITH knowledge of the truth (resolved and smallest worst error): Tikhonov's best case
"""
import numpy as np
from scipy.optimize import least_squares
import pinn_noise_core as C

NS = 200                                   # tau grid points (ReSpect default is 100; 200 gives a 0.026-0.05 dec step)
LAMBDAS = np.logspace(2, -8, 41)           # large -> small, quarter-decade steps, warm-started

def window_grid(w, ns=NS):
    """tau grid from the data window only (1/w_max .. 1/w_min), as in ReSpect."""
    return C.make_tau_grid("window", None, w, ns, None)

def solve_path(w, Gp, Gpp, lt, tg, dl, lambdas=LAMBDAS):
    Kp, Kpp = C.build_kernels(w, tg, dl)
    Kp, Kpp = Kp.astype(float), Kpp.astype(float)
    N = len(tg)
    D = np.zeros((N - 2, N))
    for j in range(N - 2):
        D[j, j:j + 3] = [1.0, -2.0, 1.0]
    h0 = np.full(N, np.log(max(Gpp.max(), 1e-12) * 0.5))
    x = np.concatenate([h0, [np.log(max(Gp.min(), 1e-12))]])
    out = []
    for lam in lambdas:
        sl = np.sqrt(lam)
        def res(x):
            H = np.exp(x[:N]); Ge = np.exp(x[N])
            r1 = (Ge + Kp @ H) / Gp - 1.0
            r2 = (Kpp @ H) / Gpp - 1.0
            return np.concatenate([r1, r2, sl * (D @ x[:N])])
        def jac(x):
            H = np.exp(x[:N]); Ge = np.exp(x[N])
            J1 = np.hstack([Kp * H[None, :] / Gp[:, None], (Ge / Gp)[:, None]])
            J2 = np.hstack([Kpp * H[None, :] / Gpp[:, None], np.zeros((len(w), 1))])
            J3 = np.hstack([sl * D, np.zeros((N - 2, 1))])
            return np.vstack([J1, J2, J3])
        sol = least_squares(res, x, jac=jac, method="trf", x_scale="jac", max_nfev=400, xtol=1e-10, ftol=1e-12, gtol=1e-10)
        x = sol.x
        r = res(x); nd = 2 * len(w)
        rho = float(np.sqrt(np.sum(r[:nd] ** 2)))
        eta = float(np.sqrt(np.sum((D @ x[:N]) ** 2)))
        out.append(dict(lam=float(lam), H=np.exp(x[:N]), Ge=float(np.exp(x[N])), rho=rho, eta=eta,
                        rms_rel=rho / np.sqrt(nd), nfev=int(sol.nfev), status=int(sol.status)))
    return out, Kp, Kpp

def lcurve_index(path):
    """index of maximum curvature of (log rho, log eta) parameterised by log lambda (Hansen)."""
    lr = np.log10([p["rho"] for p in path]); le = np.log10([max(p["eta"], 1e-300) for p in path])
    t = np.log10([p["lam"] for p in path])
    d1r, d1e = np.gradient(lr, t), np.gradient(le, t)
    d2r, d2e = np.gradient(d1r, t), np.gradient(d1e, t)
    kappa = (d1r * d2e - d2r * d1e) / np.power(d1r ** 2 + d1e ** 2 + 1e-300, 1.5)
    kappa[[0, -1]] = -np.inf
    return int(np.argmax(kappa))

DISCREPANCY_FACTOR = 1.05                  # Morozov safety factor (residual allowed up to 1.05 x noise level)

def discrepancy_index(path, eta_noise, factor=DISCREPANCY_FACTOR):
    """largest lambda whose RMS relative residual is <= factor x noise level (path ordered large -> small lambda)."""
    if eta_noise <= 0: return len(path) - 1
    ok = [i for i, p in enumerate(path) if p["rms_rel"] <= factor * eta_noise]
    return ok[0] if ok else len(path) - 1
