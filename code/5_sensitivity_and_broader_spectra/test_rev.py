"""Swan test: (1) pinn_variants.train_batch_v(loss='abs', lam=None) == pinn_noise_core.train_batch
(2) loss='rel' and lam overrides run and change the result; (3) rev_core data sanity."""
import numpy as np, pinn_noise_core as C, pinn_variants as PV, rev_core as R
w, Gp, Gpp, tau = C.make_dma_data(4)
lt, tg, dl = C.make_tau_grid("window", tau, w, 200, None)
Kp, Kpp = C.build_kernels(w, tg, dl)
used = [C.add_noise(Gp, Gpp, 0.01, C.noise_eps(4, r)) for r in range(3)]
args = (lt, Kp, Kpp, [u[0] for u in used], [u[1] for u in used], [1000, 1001, 1002])
cfg = dict(C.CONFIG); 
H0, G0 = C.train_batch(*args, steps=60, verbose=False)
H1, G1 = PV.train_batch_v(*args, steps=60, verbose=False)
print("abs default vs core: max|dH|/maxH =", float(np.max(np.abs(H0 - H1)) / np.max(H0)), " max|dGe| =", float(np.max(np.abs(G0 - G1))))
H2, _ = PV.train_batch_v(*args, steps=60, verbose=False, loss="rel")
H3, _ = PV.train_batch_v(*args, steps=60, verbose=False, lam=1e-4)
print("rel differs:", float(np.max(np.abs(H2 - H0)) / np.max(H0)), " lam1e-4 differs:", float(np.max(np.abs(H3 - H0)) / np.max(H0)))
for case in R.PART_C:
    for m in ([1] if case.startswith("LN1") else [10]):
        d = R.make_data(case, m); ltf = np.linspace(-5, 9, 1401)
        print(case, m, "n_freq", len(d["w"]), "G' range", round(d["Gp"].min(), 3), round(d["Gp"].max(), 3), "G'' max", round(d["Gpp"].max(), 3),
              "true peaks", np.round(R.true_peaks(case, m, ltf), 2).tolist())
