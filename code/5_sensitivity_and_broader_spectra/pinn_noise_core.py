"""
pinn_noise_core.py  -  shared code for the PINN relaxation-spectrum noise study.

What lives here
  1. make_dma_data      : the synthetic DMA data (same formula as the MATLAB generator,
                          checked against DMA_m2.xlsx / DMA_m3.xlsx to ~2e-16)
  2. add_noise          : relative Gaussian noise on G' and G''
  3. make_tau_grid      : 'anchored' grid (original code) or 'window' grid (data only)
  4. train_batch        : the PINN of hcc_cell2_pinn_loop.py, same maths, but
                          R independent copies trained side by side in one compiled graph
  5. find_peaks_free    : peak finder that does NOT know the true peak positions
  6. find_peaks_legacy  : the original windowed finder, kept for comparison with Fig. 11
  7. analyse_run        : all per-run metrics
"""
import numpy as np

# ------------------------------------------------------------------
# Fixed facts of the synthetic data (read from the MATLAB script and
# verified against the Excel files)
# ------------------------------------------------------------------
GE_TRUE  = 1.5
DG_TRUE  = np.array([3.0, 2.0, 1.0])
N_OMEGA  = 300
M_VALUES = [2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 100]

# Training configuration actually used in hcc_cell2_pinn_loop.py (BEST_CONFIG)
CONFIG = dict(num_fourier=64, sigma_ff=3.0, hidden_layers=6, hidden_units=256,
              learning_rate=8e-4, train_steps=30000, phase1_steps=8000,
              lambda_smooth=1e-8, w_Gpp=10.0, num_tau=800, extra_decades=1.5,
              lr_alpha=0.01, adam_b1=0.9, adam_b2=0.999, adam_eps=1e-7,
              fourier_seed=42)


def make_dma_data(m):
    """Clean G'(w), G''(w) for tau = {m, m^2, m^3}, dG = [3,2,1], Ge = 1.5."""
    tau = np.array([m, m**2, m**3], dtype=float)
    w = np.logspace(np.log10(1e-2 / tau.max()), np.log10(1e2 / tau.min()), N_OMEGA)
    x = np.outer(w, tau)
    Gp = GE_TRUE + (DG_TRUE * x**2 / (1 + x**2)).sum(1)
    Gpp = (DG_TRUE * x / (1 + x**2)).sum(1)
    return w, Gp, Gpp, tau


def noise_eps(m, rep):
    """Standard normal draws for one (m, repeat).  The SAME draws are reused at
    every noise level (only scaled), so noise levels are compared like with like."""
    rng = np.random.default_rng([20261008, int(m), int(rep)])
    return rng.standard_normal(N_OMEGA), rng.standard_normal(N_OMEGA)


def add_noise(Gp, Gpp, eta, eps):
    """Relative noise: each point is multiplied by (1 + eta * N(0,1))."""
    e1, e2 = eps
    return Gp * (1 + eta * e1), Gpp * (1 + eta * e2)


def make_tau_grid(kind, tau_known, w, num_tau, extra_decades):
    if kind == "anchored":            # original code: built from the TRUE taus
        lo = np.log10(tau_known.min()) - extra_decades
        hi = np.log10(tau_known.max()) + extra_decades
    elif kind == "window":            # data only: 1/w_max .. 1/w_min
        lo = np.log10(1.0 / w.max())
        hi = np.log10(1.0 / w.min())
    else:
        raise ValueError(kind)
    log10tau = np.linspace(lo, hi, num_tau)
    dln_tau = np.log(10.0) * (log10tau[1] - log10tau[0])
    return log10tau, 10.0**log10tau, dln_tau


def build_kernels(w, tau, dln_tau):
    wt = w.reshape(-1, 1) * tau.reshape(1, -1)
    wt2 = wt**2
    return ((wt2 / (1 + wt2)) * dln_tau).astype(np.float32), \
           ((wt / (1 + wt2)) * dln_tau).astype(np.float32)


def glorot_batch(rng_list, fan_in, fan_out):
    lim = np.sqrt(6.0 / (fan_in + fan_out))
    return np.stack([r.uniform(-lim, lim, size=(fan_in, fan_out)) for r in rng_list]).astype(np.float32)


# ------------------------------------------------------------------
# Training: R independent PINNs side by side
# ------------------------------------------------------------------
def train_batch(log10tau, Kp, Kpp, Gp_list, Gpp_list, init_seeds, cfg=CONFIG,
                steps=None, log_every=5000, verbose=True):
    """Trains len(init_seeds) independent networks at once.
    Network r sees data (Gp_list[r], Gpp_list[r]) and starts from init_seeds[r].
    Because every network has its own weights and Adam is element-wise, this is
    exactly R separate trainings, only computed together.
    Returns H (R, num_tau), Ge (R,)."""
    import tensorflow as tf
    f32 = tf.float32
    R = len(init_seeds)
    steps = cfg["train_steps"] if steps is None else steps
    # phase switch at step 8000 of 30000; shorter test runs keep the same fraction
    phase1 = cfg["phase1_steps"] if steps == cfg["train_steps"] else int(round(steps * cfg["phase1_steps"] / cfg["train_steps"]))

    lo, hi = log10tau[0], log10tau[-1]
    x = (2.0 * (log10tau - lo) / (hi - lo) - 1.0).reshape(-1, 1).astype(np.float32)
    B = np.random.default_rng(cfg["fourier_seed"]).normal(0.0, cfg["sigma_ff"],
                                                         size=(1, cfg["num_fourier"])).astype(np.float32)
    z = x @ (B * 2.0 * np.pi)
    phi = tf.constant(np.concatenate([np.sin(z), np.cos(z)], axis=1))       # (T, 2F) fixed

    sizes = [2 * cfg["num_fourier"]] + [cfg["hidden_units"]] * cfg["hidden_layers"] + [1]
    rngs = [np.random.default_rng(int(s)) for s in init_seeds]
    params = []
    for i in range(len(sizes) - 1):
        params.append(tf.Variable(glorot_batch(rngs, sizes[i], sizes[i + 1])))
        params.append(tf.Variable(np.zeros((R, 1, sizes[i + 1]), np.float32)))
    Ge_raw = tf.Variable(np.zeros((R,), np.float32))
    allv = params + [Ge_raw]
    mom = [tf.Variable(tf.zeros_like(v)) for v in allv]
    vel = [tf.Variable(tf.zeros_like(v)) for v in allv]

    Kp_t, Kpp_t = tf.constant(Kp), tf.constant(Kpp)
    Gp_t = tf.constant(np.stack(Gp_list).astype(np.float32))       # (R, Nw)
    Gpp_t = tf.constant(np.stack(Gpp_list).astype(np.float32))
    lam, wG = float(cfg["lambda_smooth"]), float(cfg["w_Gpp"])
    b1, b2, eps = cfg["adam_b1"], cfg["adam_b2"], cfg["adam_eps"]
    nh = len(sizes) - 2

    def H_of():
        h = tf.broadcast_to(phi, (R,) + tuple(phi.shape))           # (R, T, 2F)
        for i in range(nh):
            h = tf.nn.swish(tf.matmul(h, params[2 * i]) + params[2 * i + 1])
        out = tf.matmul(h, params[-2]) + params[-1]                 # (R, T, 1)
        return tf.nn.softplus(out[..., 0])                           # (R, T)

    @tf.function
    def step_fn(t, lr, use_smooth):
        with tf.GradientTape() as tape:
            H = H_of()
            Ge = tf.nn.softplus(Ge_raw)
            Gp_pred = Ge[:, None] + tf.linalg.matvec(Kp_t, H)       # Kp (Nw,T) @ H(R,T)
            Gpp_pred = tf.linalg.matvec(Kpp_t, H)
            data = tf.reduce_mean(tf.square(Gp_pred - Gp_t), 1) + wG * tf.reduce_mean(tf.square(Gpp_pred - Gpp_t), 1)
            logH = tf.math.log(H + 1e-10)
            d2 = logH[:, 2:] - 2.0 * logH[:, 1:-1] + logH[:, :-2]
            smooth = tf.reduce_mean(tf.square(d2), 1)
            per = data + use_smooth * lam * smooth                  # (R,)
            total = tf.reduce_sum(per)
        grads = tape.gradient(total, allv)
        for g, v, mm, vv in zip(grads, allv, mom, vel):
            mm.assign(b1 * mm + (1 - b1) * g)
            vv.assign(b2 * vv + (1 - b2) * g * g)
            mh = mm / (1.0 - tf.pow(b1, t))
            vh = vv / (1.0 - tf.pow(b2, t))
            v.assign_sub(lr * mh / (tf.sqrt(vh) + eps))
        return data, smooth

    lr0, alpha = cfg["learning_rate"], cfg["lr_alpha"]
    S = steps
    for s in range(steps):
        cosv = 0.5 * (1.0 + np.cos(np.pi * min(s, S) / S))
        lr = lr0 * (alpha + (1 - alpha) * cosv)
        us = 1.0 if s >= phase1 else 0.0
        data, smooth = step_fn(tf.constant(float(s + 1)), tf.constant(lr, f32), tf.constant(us, f32))
        if verbose and ((s + 1) % log_every == 0 or s == 0):
            d = data.numpy()
            print(f"    step {s+1:>6}/{steps}  data loss median {np.median(d):.3e}  max {d.max():.3e}", flush=True)
    H = H_of().numpy()
    Ge = tf.nn.softplus(Ge_raw).numpy()
    return H, Ge


# ------------------------------------------------------------------
# Peak finding
# ------------------------------------------------------------------
def prominences(H):
    """Local maxima of H and their topographic prominence (numpy only)."""
    n = len(H)
    idx = [i for i in range(1, n - 1) if H[i] > H[i - 1] and H[i] >= H[i + 1]]
    out = []
    for i in idx:
        l = i
        while l > 0 and H[l - 1] <= H[i]:
            l -= 1
        r = i
        while r < n - 1 and H[r + 1] <= H[i]:
            r += 1
        lmin = H[l:i + 1].min()
        rmin = H[i:r + 1].min()
        out.append((i, H[i] - max(lmin, rmin)))
    return out


def find_peaks_free(log10tau, H, rel_prom=0.05):
    """Peaks whose prominence is at least rel_prom * max(H).  Uses no knowledge
    of the true peak positions.  Returns sorted peak positions in log10(tau)."""
    thr = rel_prom * H.max()
    keep = sorted(i for i, p in prominences(H) if p >= thr)
    return log10tau[keep], keep


def find_peaks_legacy(log10tau, H, tau_known):
    """Exact copy of find_peaks in hcc_cell2_pinn_loop.py."""
    spacing = np.log10(tau_known[1]) - np.log10(tau_known[0])
    window = 0.45 * spacing
    peaks = []
    for t in tau_known:
        mask = np.abs(log10tau - np.log10(t)) < window
        peaks.append(log10tau[mask][np.argmax(H[mask])] if mask.sum() > 0 else np.nan)
    return np.array(peaks)


def peak_weights(log10tau, H, idx, dln_tau):
    """Area of each found peak (integral of H dln tau), split at the minima
    between neighbouring peaks.  For a 3-mode Maxwell model these should equal dG."""
    cuts = [0]
    for a, b in zip(idx[:-1], idx[1:]):
        cuts.append(a + int(np.argmin(H[a:b + 1])))
    cuts.append(len(H))
    return np.array([H[cuts[k]:cuts[k + 1]].sum() * dln_tau for k in range(len(idx))])


TOL_DEC = 0.10          # position tolerance, decades
PROMS = (0.02, 0.05, 0.10)


def analyse_run(log10tau, dln_tau, H, Ge, tau_known, Kp, Kpp, Gp_clean, Gpp_clean, Gp_used, Gpp_used):
    true = np.log10(tau_known)
    res = {"Ge": float(Ge)}
    for pr in PROMS:
        pos, idx = find_peaks_free(log10tau, H, pr)
        key = f"p{int(pr*100):02d}"
        res[f"n_found_{key}"] = int(len(pos))
        if len(pos) == 3:
            err = np.abs(pos - true)
            res[f"err_{key}"] = err.tolist()
            res[f"maxerr_{key}"] = float(err.max())
            res[f"resolved_{key}"] = bool(err.max() <= TOL_DEC)
            if pr == 0.05:
                wts = peak_weights(log10tau, H, idx, dln_tau)
                res["weights"] = wts.tolist()
                res["weight_relerr"] = (np.abs(wts - DG_TRUE) / DG_TRUE).tolist()
        else:
            res[f"err_{key}"] = [np.nan] * 3
            res[f"maxerr_{key}"] = np.nan
            res[f"resolved_{key}"] = False
    leg = find_peaks_legacy(log10tau, H, tau_known)
    res["legacy_pos"] = leg.tolist()
    res["legacy_err_abs"] = np.abs(leg - true).tolist()
    res["legacy_err_pct"] = (np.abs(leg - true) / np.abs(true) * 100).tolist()
    Gp_pred = Ge + Kp @ H
    Gpp_pred = Kpp @ H
    res["rmse_vs_used_Gp"] = float(np.sqrt(np.mean((Gp_pred - Gp_used) ** 2)))
    res["rmse_vs_used_Gpp"] = float(np.sqrt(np.mean((Gpp_pred - Gpp_used) ** 2)))
    res["rmse_vs_clean_Gp"] = float(np.sqrt(np.mean((Gp_pred - Gp_clean) ** 2)))
    res["rmse_vs_clean_Gpp"] = float(np.sqrt(np.mean((Gpp_pred - Gpp_clean) ** 2)))
    return res
