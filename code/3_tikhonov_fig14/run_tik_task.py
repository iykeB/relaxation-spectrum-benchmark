"""One task = one (m, eta): Tikhonov path over 41 lambdas for each of the 20 noise draws used by the
PINN study (noise_eps(m, r), r = 0..19; at eta = 0 the data are identical, so one draw).
Scores every lambda with pinn_noise_core.analyse_run (same metric as the PINN), then records the
lambda chosen by the L-curve, the discrepancy principle and the oracle. Writes results_tik/task_NNN.json/.npz"""
import argparse, csv, hashlib, json, os, sys, time, platform
import numpy as np
import pinn_noise_core as C, tikhonov_core as T
ap = argparse.ArgumentParser()
ap.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "-1")))
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--outdir", default="results_tik")
a = ap.parse_args()
row = list(csv.DictReader(open("tasks_tik.csv")))[a.task]
m, eta = int(row["m"]), float(row["eta"])
os.makedirs(a.outdir, exist_ok=True); stem = os.path.join(a.outdir, f"task_{a.task:03d}")
if os.path.exists(stem + ".json"): print("done already"); sys.exit(0)
w, Gp, Gpp, tau = C.make_dma_data(m)
lt, tg, dl = T.window_grid(w)
reps = [0] if eta == 0 else list(range(a.reps))
runs, Hsel = [], {k: [] for k in ("lcurve", "discrepancy", "oracle")}
t0 = time.time()
def keep(r):
    return {k: r[k] for k in ("n_found_p05", "maxerr_p05", "resolved_p05", "n_found_p02", "resolved_p02", "n_found_p10", "resolved_p10", "Ge")} | {"weights": r.get("weights")}
for rep in reps:
    Gpu, Gppu = C.add_noise(Gp, Gpp, eta, C.noise_eps(m, rep))
    path, Kp, Kpp = T.solve_path(w, Gpu, Gppu, lt, tg, dl)
    scores = [C.analyse_run(lt, dl, p["H"], p["Ge"], tau, Kp, Kpp, Gp, Gpp, Gpu, Gppu) for p in path]
    il, idp = T.lcurve_index(path), T.discrepancy_index(path, eta)
    ok = [i for i, s in enumerate(scores) if s["resolved_p05"]]
    io = min(ok, key=lambda i: scores[i]["maxerr_p05"]) if ok else int(np.nanargmin([s["maxerr_p05"] if s["n_found_p05"] == 3 else np.inf for s in scores] + [np.inf])) if any(s["n_found_p05"] == 3 for s in scores) else len(path) - 1
    rec = dict(rep=rep, any_lambda_resolves=bool(ok), n_lambda_resolving=len(ok),
               path=[dict(lam=p["lam"], rms_rel=p["rms_rel"], eta=p["eta"], status=p["status"], nfev=p["nfev"],
                          n_found=s["n_found_p05"], maxerr=s["maxerr_p05"], resolved=s["resolved_p05"]) for p, s in zip(path, scores)])
    for name, i in (("lcurve", il), ("discrepancy", idp), ("oracle", io)):
        rec[name] = dict(index=i, lam=path[i]["lam"], rms_rel=path[i]["rms_rel"], **keep(scores[i]))
        Hsel[name].append(path[i]["H"].astype(np.float32))
    runs.append(rec)
    print(f"rep {rep:2d}: Lcurve lam {rec['lcurve']['lam']:.1e} res {rec['lcurve']['resolved_p05']} | discr lam {rec['discrepancy']['lam']:.1e} res {rec['discrepancy']['resolved_p05']} | any {rec['any_lambda_resolves']}", flush=True)
meta = dict(task=a.task, m=m, eta=eta, spacing_dec=float(np.log10(m)), tau=tau.tolist(), reps=len(reps), ns=T.NS,
            lambdas=T.LAMBDAS.tolist(), elapsed_s=time.time() - t0, host=platform.node(), job=os.environ.get("SLURM_JOB_ID", ""),
            core_md5=hashlib.md5(open(C.__file__, "rb").read()).hexdigest(), tik_md5=hashlib.md5(open(T.__file__, "rb").read()).hexdigest())
np.savez_compressed(stem + ".npz", log10tau=lt, **{f"H_{k}": np.array(v) for k, v in Hsel.items()})
json.dump(dict(meta=meta, runs=runs), open(stem + ".json", "w"), default=float)
print(f"task {a.task} done in {meta['elapsed_s']/60:.1f} min")
