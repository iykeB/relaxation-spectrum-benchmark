# ============================================================
# HCC Cell 2 — PINN training loop  (Keras 3 / TF 2.17 native)
# No legacy keras, no tf_keras package needed
# ============================================================

import numpy as np
import tensorflow as tf
import pickle
import time

np.random.seed(42)
tf.random.set_seed(42)

DTYPE = tf.float32

# ── Confirm GPU ───────────────────────────────────────────────
gpus = tf.config.list_physical_devices("GPU")
print(f"GPUs available: {len(gpus)}")
for g in gpus:
    print(f"  {g}")

# ── Load data ─────────────────────────────────────────────────
with open("dma_data.pkl", "rb") as f:
    dma_data = pickle.load(f)
print(f"Loaded dma_data: m values = {sorted(dma_data.keys())}\n")


# ============================================================
# tau-grid
# ============================================================

def make_tau_grid_anchored(tau_known, num_tau=800, extra_decades=1.5):
    log10_min = np.log10(tau_known.min()) - extra_decades
    log10_max = np.log10(tau_known.max()) + extra_decades
    log10tau  = np.linspace(log10_min, log10_max, num_tau)
    tau       = 10.0 ** log10tau
    dln_tau   = np.log(10.0) * (log10tau[1] - log10tau[0])
    spacing   = log10tau[1] - log10tau[0]
    for t in tau_known:
        residual = np.abs(np.log10(t) - log10tau).min()
    return log10tau, tau, dln_tau


def build_kernels(omega, tau, dln_tau):
    omega = omega.reshape(-1, 1)
    tau   = tau.reshape(1, -1)
    wt    = omega * tau
    wt2   = wt ** 2
    Kp    = (wt2 / (1.0 + wt2)) * dln_tau
    Kpp   = (wt  / (1.0 + wt2)) * dln_tau
    return Kp.astype(np.float32), Kpp.astype(np.float32)


# ============================================================
# Network — pure tf.Variable weights, no keras Model subclass
# This avoids all Keras 2 vs Keras 3 compatibility issues
# ============================================================

def make_network(num_fourier=64, sigma=3.0,
                 num_hidden=6, hidden_units=256, seed=42):
    """
    Returns (params, forward_fn) where:
      params      — list of tf.Variables (weights + biases)
      forward_fn  — callable: x (N,1) -> raw output (N,1)
    Uses Swish activation, random Fourier feature embedding.
    """
    rng  = np.random.default_rng(seed)
    B_np = rng.normal(0.0, sigma, size=(1, num_fourier)).astype(np.float32)
    B    = tf.constant(B_np)   # fixed, not trained

    params = []

    # Layer sizes: input=2*num_fourier, hidden x num_hidden, output=1
    layer_sizes = [2 * num_fourier] + [hidden_units] * num_hidden + [1]

    for i in range(len(layer_sizes) - 1):
        W = tf.Variable(
            tf.initializers.GlorotUniform()(shape=(layer_sizes[i],
                                                   layer_sizes[i+1])),
            dtype=DTYPE, name=f"W{i}")
        b = tf.Variable(
            tf.zeros([layer_sizes[i+1]], dtype=DTYPE),
            name=f"b{i}")
        params.extend([W, b])

    def forward(x):
        # Fourier embedding
        z   = tf.matmul(x, B * 2.0 * np.pi)
        h   = tf.concat([tf.math.sin(z), tf.math.cos(z)], axis=-1)
        # Hidden layers with swish
        n_hidden = len(layer_sizes) - 2
        for i in range(n_hidden):
            W, b = params[2*i], params[2*i+1]
            h = tf.nn.swish(tf.matmul(h, W) + b)
        # Output layer (no activation)
        W_out = params[-2]
        b_out = params[-1]
        return tf.matmul(h, W_out) + b_out

    return params, forward


def smoothness_loss_logH(H_vec):
    eps  = tf.constant(1e-10, dtype=DTYPE)
    logH = tf.math.log(tf.reshape(H_vec, (-1,)) + eps)
    d2   = logH[2:] - 2.0 * logH[1:-1] + logH[:-2]
    return tf.reduce_mean(tf.square(d2))


# ============================================================
# Training function
# ============================================================

BEST_CONFIG = {
    "num_fourier"  : 64,
    "sigma_ff"     : 3.0,
    "hidden_layers": 6,
    "hidden_units" : 256,
    "learning_rate": 8e-4,
    "train_steps"  : 15000,
    "phase1_steps" : 4000,
    "lambda_smooth": 1e-8,
    "w_Gpp"        : 10.0,
}


def train_pinn(omega, Gp_data, Gpp_data,
               log10tau, Kp_np, Kpp_np, cfg, label=""):

    lo, hi  = log10tau[0], log10tau[-1]
    x_tau   = ((2.0 * (log10tau - lo) / (hi - lo) - 1.0)
               .reshape(-1, 1).astype(np.float32))

    x_tau_tf = tf.constant(x_tau)
    Kp_tf    = tf.constant(Kp_np)
    Kpp_tf   = tf.constant(Kpp_np)
    Gp_tf    = tf.constant(Gp_data.astype(np.float32))
    Gpp_tf   = tf.constant(Gpp_data.astype(np.float32))

    params, forward = make_network(
        num_fourier  = cfg["num_fourier"],
        sigma        = cfg["sigma_ff"],
        num_hidden   = cfg["hidden_layers"],
        hidden_units = cfg["hidden_units"],
        seed         = 42,
    )
    Ge_raw = tf.Variable(0.0, dtype=DTYPE)
    all_vars = params + [Ge_raw]

    steps        = cfg["train_steps"]
    phase1_steps = cfg["phase1_steps"]
    lam          = cfg["lambda_smooth"]
    w_Gpp        = cfg["w_Gpp"]
    lr_init      = cfg["learning_rate"]

    # Cosine decay schedule
    def get_lr(step):
        alpha   = 0.01
        cos_val = 0.5 * (1.0 + np.cos(np.pi * min(step, steps) / steps))
        return lr_init * (alpha + (1 - alpha) * cos_val)

    log_every = steps // 5

    for step in range(steps):
        lr = get_lr(step)
        use_smooth = (step >= phase1_steps)

        with tf.GradientTape() as tape:
            H_raw    = forward(x_tau_tf)
            H_vec    = tf.reshape(tf.nn.softplus(H_raw), (-1,))
            Ge       = tf.nn.softplus(Ge_raw)

            Gp_pred  = Ge + tf.linalg.matvec(Kp_tf,  H_vec)
            Gpp_pred =      tf.linalg.matvec(Kpp_tf, H_vec)

            loss_Gp   = tf.reduce_mean(tf.square(Gp_pred  - Gp_tf))
            loss_Gpp  = tf.reduce_mean(tf.square(Gpp_pred - Gpp_tf))
            data_loss = loss_Gp + w_Gpp * loss_Gpp

            smooth = smoothness_loss_logH(H_vec)
            total  = data_loss + (lam * smooth if use_smooth else 0.0)

        grads = tape.gradient(total, all_vars)

        # Manual Adam update — no keras optimizer needed
        if step == 0:
            m_vars = [tf.Variable(tf.zeros_like(v)) for v in all_vars]
            v_vars = [tf.Variable(tf.zeros_like(v)) for v in all_vars]
            beta1, beta2, eps_adam = 0.9, 0.999, 1e-7

        t_adam = step + 1
        for i, (g, v) in enumerate(zip(grads, all_vars)):
            if g is None:
                continue
            m_vars[i].assign(beta1 * m_vars[i] + (1 - beta1) * g)
            v_vars[i].assign(beta2 * v_vars[i] + (1 - beta2) * g * g)
            m_hat = m_vars[i] / (1.0 - beta1 ** t_adam)
            v_hat = v_vars[i] / (1.0 - beta2 ** t_adam)
            v.assign_sub(lr * m_hat / (tf.sqrt(v_hat) + eps_adam))

        if (step + 1) % log_every == 0:
            phase = "ph2" if use_smooth else "ph1"
            print(f"  [{label}|{phase}] step {step+1}/{steps} | "
                  f"total {total.numpy():.3e} | "
                  f"data {data_loss.numpy():.3e}")

    H_final  = tf.nn.softplus(forward(x_tau_tf)).numpy().reshape(-1)
    Ge_final = float(tf.nn.softplus(Ge_raw).numpy())
    return H_final, Ge_final


# ============================================================
# Peak finder
# ============================================================

def find_peaks(log10tau, H, tau_known):
    spacing = np.log10(tau_known[1]) - np.log10(tau_known[0])
    window  = 0.45 * spacing
    peaks   = []
    for t in tau_known:
        log_t = np.log10(t)
        mask  = np.abs(log10tau - log_t) < window
        peaks.append(
            log10tau[mask][np.argmax(H[mask])] if mask.sum() > 0 else np.nan)
    return np.array(peaks)


# ============================================================
# Main loop
# ============================================================

M_VALUES    = sorted(dma_data.keys())
NUM_TAU     = 800
EXTRA_DEC   = 2.0
all_results = {}
t_total_start = time.time()

for m in M_VALUES:
    d         = dma_data[m]
    tau_known = d["tau"]
    t_start   = time.time()

    print(f"\n{'='*60}")
    print(f"m = {m}  |  tau = {tau_known}  |  "
          f"spacing = {d['spacing']:.3f} decades")
    print('='*60)

    log10tau, tau_grid, dln_tau = make_tau_grid_anchored(
        tau_known, num_tau=NUM_TAU, extra_decades=EXTRA_DEC)
    Kp, Kpp = build_kernels(d["omega"], tau_grid, dln_tau)

    H_final, Ge_final = train_pinn(
        d["omega"], d["Gp"], d["Gpp"],
        log10tau, Kp, Kpp,
        BEST_CONFIG, label=f"m={m}"
    )

    Gp_pred  = Ge_final + (Kp  @ H_final)
    Gpp_pred =            (Kpp @ H_final)

    peaks_recovered = find_peaks(log10tau, H_final, tau_known)
    peaks_true      = np.log10(tau_known)
    errors_abs      = np.abs(peaks_recovered - peaks_true)
    errors_pct      = errors_abs / np.abs(peaks_true) * 100.0

    elapsed = time.time() - t_start
    print(f"\n  Peak diagnostic  (m={m},  elapsed {elapsed:.1f}s):")
    print(f"  {'tau':>10}  {'true':>8}  {'recovered':>10}  "
          f"{'abs err':>9}  {'pct err':>8}")
    for i, t in enumerate(tau_known):
        print(f"  {t:>10.1f}  {peaks_true[i]:>8.4f}  "
              f"{peaks_recovered[i]:>10.4f}  "
              f"{errors_abs[i]:>9.4f}  {errors_pct[i]:>7.3f}%")

    all_results[m] = {
        "m"              : m,
        "tau_known"      : tau_known,
        "spacing_dec"    : d["spacing"],
        "log10tau"       : log10tau,
        "H"              : H_final,
        "Ge"             : Ge_final,
        "Gp_pred"        : Gp_pred,
        "Gpp_pred"       : Gpp_pred,
        "omega"          : d["omega"],
        "Gp_data"        : d["Gp"],
        "Gpp_data"       : d["Gpp"],
        "peaks_true"     : peaks_true,
        "peaks_recovered": peaks_recovered,
        "errors_abs"     : errors_abs,
        "errors_pct"     : errors_pct,
        "elapsed_s"      : elapsed,
    }

total_time = time.time() - t_total_start
print(f"\n{'='*60}")
print(f"All {len(M_VALUES)} runs complete. "
      f"Total time: {total_time/60:.1f} minutes.")
print('='*60)

with open("all_results.pkl", "wb") as f:
    pickle.dump(all_results, f)
print("Saved: all_results.pkl")
