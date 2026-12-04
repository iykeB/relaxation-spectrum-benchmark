"""Same as run_task.py, but with the configuration of the published run
(train_steps 15000, phase1_steps 4000, extra_decades 2.0).  Everything else,
including the noise draws, init seeds and metrics, is identical."""
import argparse, csv, hashlib, json, os, platform, sys, time
import numpy as np
import pinn_noise_core as C

PUB = dict(C.CONFIG, train_steps=15000, phase1_steps=4000, extra_decades=2.0)

ap = argparse.ArgumentParser()
ap.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "-1")))
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--steps", type=int, default=None, help="override for smoke tests only")
ap.add_argument("--outdir", default="results_pubcfg")
a = ap.parse_args()

row = list(csv.DictReader(open("tasks_pubcfg.csv")))[a.task]
arm, grid, m, eta = row["arm"], row["grid"], int(row["m"]), float(row["eta"])
os.makedirs(a.outdir, exist_ok=True)
stem = os.path.join(a.outdir, f"task_{a.task:03d}")
if os.path.exists(stem + ".json"):
    print(f"task {a.task} already done -> skipping"); sys.exit(0)

import tensorflow as tf
print(f"task {a.task}: arm={arm} grid={grid} m={m} eta={eta} reps={a.reps} cfg=PUB")
print(f"TF {tf.__version__}  GPUs: {tf.config.list_physical_devices('GPU')}  host {platform.node()}", flush=True)

w, Gp, Gpp, tau = C.make_dma_data(m)
lt, tg, dl = C.make_tau_grid(grid, tau, w, PUB["num_tau"], PUB["extra_decades"])
Kp, Kpp = C.build_kernels(w, tg, dl)
reps = list(range(a.reps))
used = [C.add_noise(Gp, Gpp, eta, C.noise_eps(m, r)) for r in reps]
t0 = time.time()
H, Ge = C.train_batch(lt, Kp, Kpp, [u[0] for u in used], [u[1] for u in used],
                      [1000 + r for r in reps], cfg=PUB, steps=a.steps)
elapsed = time.time() - t0
runs = []
for k, r in enumerate(reps):
    res = C.analyse_run(lt, dl, H[k], Ge[k], tau, Kp, Kpp, Gp, Gpp, *used[k])
    res.update(rep=r, init_seed=1000 + r)
    runs.append(res)
    print(f"  rep {r:>2}: n_found={res['n_found_p05']}  maxerr={res['maxerr_p05']:.4f}  "
          f"resolved={res['resolved_p05']}  Ge={res['Ge']:.3f}", flush=True)
core_md5 = hashlib.md5(open(C.__file__, "rb").read()).hexdigest()
meta = dict(task=a.task, arm=arm, grid=grid, m=m, eta=eta, spacing_dec=float(np.log10(m)),
            tau=tau.tolist(), reps=a.reps, steps=a.steps or PUB["train_steps"],
            config=PUB, tol_dec=C.TOL_DEC, elapsed_s=elapsed, tf=tf.__version__,
            host=platform.node(), job=os.environ.get("SLURM_JOB_ID", ""), core_md5=core_md5)
np.savez_compressed(stem + ".npz", H=H.astype(np.float32), Ge=Ge, log10tau=lt)
json.dump(dict(meta=meta, runs=runs), open(stem + ".json", "w"), default=float)
print(f"done task {a.task} in {elapsed/60:.1f} min -> {stem}.json")
