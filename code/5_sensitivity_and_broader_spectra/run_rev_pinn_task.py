"""One PINN task of the revision study (20 trainings batched on one GPU). See make_tasks_rev.py."""
import argparse, csv, json, os, sys, time, platform, hashlib
import numpy as np
import pinn_noise_core as C, rev_core as R, pinn_variants as PV

ap = argparse.ArgumentParser(); ap.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "-1")))
ap.add_argument("--tasks", default="tasks_rev_pinn.csv"); ap.add_argument("--outdir", default="results_pinn")
ap.add_argument("--reps", type=int, default=20); ap.add_argument("--steps", type=int, default=None, help="smoke tests only")
a = ap.parse_args()
row = list(csv.DictReader(open(a.tasks)))[a.task]
part, v, case, m, eta = row["part"], row["variant"], row["case"], int(row["m"]), float(row["eta"])
od = os.path.join(a.outdir, v, case); os.makedirs(od, exist_ok=True); stem = os.path.join(od, f"task_{a.task:04d}")
if os.path.exists(stem + ".json"): print("done already"); sys.exit(0)
import tensorflow as tf
LAMS = {"_l6": 1e-6, "_l4": 1e-4, "_l0": 1.0, "_lp2": 100.0}
lam = next((x for s, x in LAMS.items() if v.endswith(s)), None)
loss = "rel" if "_rel" in v else "abs"
reps = list(range(a.reps))
if part == "S":
    w, Gp0, Gpp0, tau = C.make_dma_data(m)
    nt = 200 if "_w200" in v else 800
    lt, tg, dl = C.make_tau_grid("window", tau, w, nt, None)
    used = [C.add_noise(Gp0, Gpp0, eta, C.noise_eps(m, r)) for r in reps]
else:
    d = R.make_data(case, m); w, Gp0, Gpp0 = d["w"], d["Gp"], d["Gpp"]
    lo, hi = np.log10(1.0 / w.max()), np.log10(1.0 / w.min()); nt = int(round((hi - lo) * 100)) + 1
    lt = np.linspace(lo, hi, nt); tg = 10.0 ** lt; dl = np.log(10.0) * (lt[1] - lt[0])
    used = [C.add_noise(Gp0, Gpp0, eta, R.noise_eps(case, m, r, len(w))) for r in reps]
Kp, Kpp = C.build_kernels(w, tg, dl)
t0 = time.time()
H, Ge = PV.train_batch_v(lt, Kp, Kpp, [u[0] for u in used], [u[1] for u in used], [1000 + r for r in reps], steps=a.steps, loss=loss, lam=lam)
el = time.time() - t0
runs = []
for k, r in enumerate(reps):
    if part == "S":
        s = C.analyse_run(lt, dl, H[k], Ge[k], tau, Kp.astype(float), Kpp.astype(float), Gp0, Gpp0, used[k][0], used[k][1])
        s = dict(rep=r, Ge=float(Ge[k]), success=bool(s["resolved_p05"]), n_found=s["n_found_p05"], maxerr=s["maxerr_p05"],
                 weight_relerr=s.get("weight_relerr"))
    else:
        s = R.score(case, m, lt, H[k], dl); s.update(rep=r, Ge=float(Ge[k]))
    runs.append(s)
    print(f"{v} {case} m={m} eta={eta:g} rep {r}: n={s['n_found']} success={s['success']}", flush=True)
meta = dict(task=a.task, part=part, variant=v, case=case, m=m, spacing_dec=float(np.log10(m)), eta=eta, loss=loss,
            lam=lam if lam is not None else C.CONFIG["lambda_smooth"], num_tau=nt, n_freq=len(w), reps=len(reps),
            steps=a.steps or C.CONFIG["train_steps"], config=C.CONFIG, elapsed_s=el, tf=tf.__version__, host=platform.node(),
            gpu=str(tf.config.list_physical_devices("GPU")), job=os.environ.get("SLURM_JOB_ID", ""),
            md5={f: hashlib.md5(open(f, "rb").read()).hexdigest() for f in ("pinn_noise_core.py", "pinn_variants.py", "rev_core.py", "ws_core.py")})
np.savez_compressed(stem + ".npz", H=H.astype(np.float32), Ge=Ge, log10tau=lt)
json.dump(dict(meta=meta, runs=runs), open(stem + ".json", "w"), default=float)
print(f"done task {a.task} in {el/60:.1f} min")
