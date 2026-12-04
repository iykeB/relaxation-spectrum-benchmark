"""
pinn_variants.py - the PINN trainer of pinn_noise_core.train_batch with two switches for the
revision sensitivity study:
  loss = 'abs' : MSE(G') + w_G'' MSE(G'')         (the published loss; default)
         'rel' : mean (G'_pred/G' - 1)^2 + mean (G''_pred/G'' - 1)^2  (relative residuals, as Tikhonov)
  lam  = curvature penalty weight (default: CONFIG['lambda_smooth'] = 1e-8)
Everything else is a verbatim copy. test_rev.py checks that loss='abs', lam=None reproduces
pinn_noise_core.train_batch exactly.
"""
import numpy as np
from pinn_noise_core import CONFIG, glorot_batch


def train_batch_v(log10tau, Kp, Kpp, Gp_list, Gpp_list, init_seeds, cfg=CONFIG,
                steps=None, log_every=5000, verbose=True, loss='abs', lam=None):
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
    lam, wG = float(cfg["lambda_smooth"] if lam is None else lam), float(cfg["w_Gpp"])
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
            if loss == 'abs':
                data = tf.reduce_mean(tf.square(Gp_pred - Gp_t), 1) + wG * tf.reduce_mean(tf.square(Gpp_pred - Gpp_t), 1)
            else:   # relative residuals, unweighted, as in the Tikhonov (ReSpect) objective
                data = tf.reduce_mean(tf.square(Gp_pred / Gp_t - 1.0), 1) + tf.reduce_mean(tf.square(Gpp_pred / Gpp_t - 1.0), 1)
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


