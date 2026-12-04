"""Check that train_batch reproduces the original eager training of
hcc_cell2_pinn_loop.py exactly, for each of R networks trained together."""
import numpy as np, tensorflow as tf
import pinn_noise_core as C

cfg = dict(C.CONFIG); cfg.update(hidden_units=32, hidden_layers=3, num_tau=200, train_steps=60, phase1_steps=20,
                                 lambda_smooth=1e-3)   # larger lambda so phase 2 visibly matters in the test
m = 4
w, Gp, Gpp, tau = C.make_dma_data(m)
lt, tg, dl = C.make_tau_grid("anchored", tau, w, cfg["num_tau"], cfg["extra_decades"])
Kp, Kpp = C.build_kernels(w, tg, dl)
seeds = [7, 8, 9]
data = [(Gp, Gpp)] + [C.add_noise(Gp, Gpp, 0.05, C.noise_eps(m, r)) for r in (1, 2)]
Hb, Geb = C.train_batch(lt, Kp, Kpp, [d[0] for d in data], [d[1] for d in data], seeds, cfg, verbose=False)

# ---- original code path (copied from hcc_cell2_pinn_loop.py), weights injected ----
DTYPE = tf.float32
def original(Gp_data, Gpp_data, seed):
    lo, hi = lt[0], lt[-1]
    x_tau_tf = tf.constant(((2.0*(lt-lo)/(hi-lo)-1.0).reshape(-1,1)).astype(np.float32))
    B = tf.constant(np.random.default_rng(42).normal(0.0, cfg["sigma_ff"], size=(1, 64)).astype(np.float32))
    sizes = [128] + [cfg["hidden_units"]]*cfg["hidden_layers"] + [1]
    rng = [np.random.default_rng(seed)]
    params = []
    for i in range(len(sizes)-1):
        params += [tf.Variable(C.glorot_batch(rng, sizes[i], sizes[i+1])[0]), tf.Variable(tf.zeros([sizes[i+1]]))]
    def forward(x):
        z = tf.matmul(x, B*2.0*np.pi); h = tf.concat([tf.math.sin(z), tf.math.cos(z)], axis=-1)
        for i in range(len(sizes)-2):
            h = tf.nn.swish(tf.matmul(h, params[2*i]) + params[2*i+1])
        return tf.matmul(h, params[-2]) + params[-1]
    Ge_raw = tf.Variable(0.0); allv = params + [Ge_raw]
    Kp_tf, Kpp_tf = tf.constant(Kp), tf.constant(Kpp)
    Gp_tf, Gpp_tf = tf.constant(Gp_data.astype(np.float32)), tf.constant(Gpp_data.astype(np.float32))
    steps, p1, lam, wG, lr0 = cfg["train_steps"], cfg["phase1_steps"], cfg["lambda_smooth"], cfg["w_Gpp"], cfg["learning_rate"]
    def get_lr(step):
        cv = 0.5*(1.0+np.cos(np.pi*min(step, steps)/steps)); return lr0*(0.01+(1-0.01)*cv)
    for step in range(steps):
        lr = get_lr(step); us = step >= p1
        with tf.GradientTape() as tape:
            H = tf.reshape(tf.nn.softplus(forward(x_tau_tf)), (-1,)); Ge = tf.nn.softplus(Ge_raw)
            dl_ = tf.reduce_mean(tf.square(Ge + tf.linalg.matvec(Kp_tf, H) - Gp_tf)) + wG*tf.reduce_mean(tf.square(tf.linalg.matvec(Kpp_tf, H) - Gpp_tf))
            logH = tf.math.log(H + 1e-10); d2 = logH[2:] - 2.0*logH[1:-1] + logH[:-2]
            total = dl_ + (lam*tf.reduce_mean(tf.square(d2)) if us else 0.0)
        grads = tape.gradient(total, allv)
        if step == 0:
            mv = [tf.Variable(tf.zeros_like(v)) for v in allv]; vv = [tf.Variable(tf.zeros_like(v)) for v in allv]
        t = step + 1
        for i, (g, v) in enumerate(zip(grads, allv)):
            mv[i].assign(0.9*mv[i] + 0.1*g); vv[i].assign(0.999*vv[i] + 0.001*g*g)
            v.assign_sub(lr*(mv[i]/(1-0.9**t))/(tf.sqrt(vv[i]/(1-0.999**t)) + 1e-7))
    return tf.nn.softplus(forward(x_tau_tf)).numpy().reshape(-1), float(tf.nn.softplus(Ge_raw).numpy())

for r, s in enumerate(seeds):
    Ho, Geo = original(*data[r], s)
    print(f"net {r}: max |H_batch - H_orig| / max H = {np.abs(Hb[r]-Ho).max()/Ho.max():.2e}   Ge diff = {abs(Geb[r]-Geo):.2e}")
