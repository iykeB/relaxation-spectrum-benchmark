"""One task = (case, m, eta, chunk of noise draws). For each draw: Tikhonov path over all lambdas,
score every lambda, then record the L-curve choice and the ReSpect-rule choice.
Writes results/<case>/task_XXXXX.json (+ .npz with the chosen spectra)."""
import argparse, csv, json, os, sys, time, hashlib, platform
import numpy as np
import ws_core as W, tikhonov_core as T, pinn_noise_core as C

LAM_ORIG = T.LAMBDAS                                   # 1e2 .. 1e-8, as in the original study
LAM_WIDE = np.logspace(3, -10, 53)                     # wider sweep for the fixed-window cases
ap = argparse.ArgumentParser(); ap.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "-1")))
ap.add_argument("--tasks", default="tasks_ws.csv"); ap.add_argument("--outdir", default="results")
a = ap.parse_args()
row = list(csv.DictReader(open(a.tasks)))[a.task]
case, m, eta, r0, r1 = row["case"], int(row["m"]), float(row["eta"]), int(row["rep0"]), int(row["rep1"])
od = os.path.join(a.outdir, case); os.makedirs(od, exist_ok=True); stem = os.path.join(od, f"task_{a.task:05d}")
if os.path.exists(stem + ".json"): print("done already"); sys.exit(0)
d = W.make_data(case, m); w = d["w"]
lt, tg, dl = W.tau_grid(case, w)
lams = LAM_ORIG if case == "A0_original" else LAM_WIDE
t0 = time.time(); runs = []; Hs = {"lcurve": [], "respect": []}
for rep in range(r0, r1):
    eps = W.noise_eps(case, m, rep, len(w))
    Gp, Gpp = C.add_noise(d["Gp"], d["Gpp"], eta, eps)
    path, Kp, Kpp = T.solve_path(w, Gp, Gpp, lt, tg, dl, lambdas=lams)
    sc = [W.score(lt, p["H"], d["lt"], d["role"], m) for p in path]
    il, ir = T.lcurve_index(path), W.respect_index(path)
    rec = dict(rep=rep, path=[dict(lam=p["lam"], rms_rel=p["rms_rel"], eta=p["eta"], status=p["status"], **{k: s[k] for k in ("n_found", "success_all", "success_mid", "anchors_ok", "maxerr_mid")}) for p, s in zip(path, sc)])
    for name, i in (("lcurve", il), ("respect", ir)):
        rec[name] = dict(index=i, lam=path[i]["lam"], rms_rel=path[i]["rms_rel"], Ge=path[i]["Ge"], **sc[i])
        Hs[name].append(path[i]["H"].astype(np.float32))
    runs.append(rec)
    print(f"{case} m={m} eta={eta:g} rep {rep}: Lcurve lam {rec['lcurve']['lam']:.1e} all {rec['lcurve']['success_all']} mid {rec['lcurve']['success_mid']} | ReSpect lam {rec['respect']['lam']:.1e} all {rec['respect']['success_all']} mid {rec['respect']['success_mid']}", flush=True)
meta = dict(task=a.task, case=case, m=m, spacing_dec=float(np.log10(m)), eta=eta, reps=[r0, r1], modes_log10tau=d["lt"].tolist(), strengths=d["g"].tolist(),
            roles=d["role"].tolist(), n_freq=len(w), n_tau=len(lt), lambdas=lams.tolist(), elapsed_s=time.time() - t0, host=platform.node(),
            job=os.environ.get("SLURM_JOB_ID", ""), ws_md5=hashlib.md5(open(W.__file__, "rb").read()).hexdigest())
np.savez_compressed(stem + ".npz", log10tau=lt, **{f"H_{k}": np.array(v) for k, v in Hs.items()})
json.dump(dict(meta=meta, runs=runs), open(stem + ".json", "w"), default=float)
print(f"task {a.task} done in {meta['elapsed_s']/60:.1f} min")
