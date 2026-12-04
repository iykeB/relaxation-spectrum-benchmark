"""PINN on the whole-spectrum cases: one task = (case, m, eta), 20 trainings (own init + own noise draw)
batched on one GPU, published configuration (C.CONFIG, 30,000 steps). The tau grid is built from the
data window only (no knowledge of the true modes) with NUM_TAU_PER_DEC points per decade.
Writes results_pinn/<case>/task_XXX.json (+ .npz with the spectra)."""
import argparse, csv, json, os, sys, time, platform, hashlib
import numpy as np
import ws_core as W, pinn_noise_core as C

NUM_TAU_PER_DEC = 100
ap = argparse.ArgumentParser(); ap.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "-1")))
ap.add_argument("--tasks", default="tasks_ws_pinn.csv"); ap.add_argument("--outdir", default="results_pinn")
ap.add_argument("--reps", type=int, default=20); ap.add_argument("--steps", type=int, default=None, help="smoke tests only")
a = ap.parse_args()
row = list(csv.DictReader(open(a.tasks)))[a.task]
case, m, eta = row["case"], int(row["m"]), float(row["eta"])
od = os.path.join(a.outdir, case); os.makedirs(od, exist_ok=True); stem = os.path.join(od, f"task_{a.task:04d}")
if os.path.exists(stem + ".json"): print("done already"); sys.exit(0)
import tensorflow as tf
d = W.make_data(case, m); w = d["w"]
lo, hi = np.log10(1.0 / w.max()), np.log10(1.0 / w.min())
nt = int(round((hi - lo) * NUM_TAU_PER_DEC)) + 1
lt = np.linspace(lo, hi, nt); tg = 10.0 ** lt; dl = np.log(10.0) * (lt[1] - lt[0])
Kp, Kpp = C.build_kernels(w, tg, dl)
reps = list(range(a.reps))   # 20 trainings at every noise level (own initialisation each)
used = [C.add_noise(d["Gp"], d["Gpp"], eta, W.noise_eps(case, m, r, len(w))) for r in reps]
t0 = time.time()
H, Ge = C.train_batch(lt, Kp, Kpp, [u[0] for u in used], [u[1] for u in used], [1000 + r for r in reps], steps=a.steps)
runs = []
for k, r in enumerate(reps):
    s = W.score(lt, H[k], d["lt"], d["role"], m); s.update(rep=r, Ge=float(Ge[k])); runs.append(s)
    print(f"{case} m={m} eta={eta:g} rep {r}: n={s['n_found']} all={s['success_all']} mid={s['success_mid']}", flush=True)
meta = dict(task=a.task, case=case, m=m, spacing_dec=float(np.log10(m)), eta=eta, reps=len(reps), steps=a.steps or C.CONFIG["train_steps"],
            config=C.CONFIG, num_tau=nt, n_freq=len(w), modes_log10tau=d["lt"].tolist(), roles=d["role"].tolist(), elapsed_s=time.time() - t0,
            tf=tf.__version__, host=platform.node(), job=os.environ.get("SLURM_JOB_ID", ""), ws_md5=hashlib.md5(open(W.__file__, "rb").read()).hexdigest())
np.savez_compressed(stem + ".npz", H=H.astype(np.float32), Ge=Ge, log10tau=lt)
json.dump(dict(meta=meta, runs=runs), open(stem + ".json", "w"), default=float)
print(f"done task {a.task} in {meta['elapsed_s']/60:.1f} min")
