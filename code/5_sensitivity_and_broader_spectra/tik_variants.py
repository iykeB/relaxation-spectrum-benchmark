"""
tik_variants.py - tikhonov_core.solve_path with a residual switch for the revision study.
  resid = 'rel' : (G'_model/G' - 1), (G''_model/G'' - 1)              (published; identical to tikhonov_core)
          'abs' : (G'_model - G'), sqrt(w) (G''_model - G''), w = 10   (the PINN's weighted absolute residuals)
Parameterisation (H = exp(h), G_e = exp(g)), second-difference penalty, warm start and solver
settings are copied from tikhonov_core.solve_path. test_rev.py checks resid='rel' against it.
"""
import numpy as np
from scipy.optimize import least_squares
import pinn_noise_core as C

W_GPP = 10.0


def solve_path_v(w, Gp, Gpp, lt, tg, dl, lambdas, resid="rel", wG=W_GPP):
    Kp, Kpp = C.build_kernels(w, tg, dl)
    Kp, Kpp = Kp.astype(float), Kpp.astype(float)
    N = len(tg)
    D = np.zeros((N - 2, N))
    for j in range(N - 2):
        D[j, j:j + 3] = [1.0, -2.0, 1.0]
    h0 = np.full(N, np.log(max(Gpp.max(), 1e-12) * 0.5))
    x = np.concatenate([h0, [np.log(max(Gp.min(), 1e-12))]])
    sw = np.sqrt(wG)
    if resid == "rel":
        s1, s2 = 1.0 / Gp, 1.0 / Gpp            # r = (model - data) / data = model/data - 1
    else:
        s1, s2 = np.ones_like(Gp), np.full_like(Gpp, sw)
    out = []
    for lam in lambdas:
        sl = np.sqrt(lam)

        def res(x):
            H = np.exp(x[:N]); Ge = np.exp(x[N])
            r1 = (Ge + Kp @ H - Gp) * s1
            r2 = (Kpp @ H - Gpp) * s2
            return np.concatenate([r1, r2, sl * (D @ x[:N])])

        def jac(x):
            H = np.exp(x[:N]); Ge = np.exp(x[N])
            J1 = np.hstack([Kp * H[None, :] * s1[:, None], (Ge * s1)[:, None]])
            J2 = np.hstack([Kpp * H[None, :] * s2[:, None], np.zeros((len(w), 1))])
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
