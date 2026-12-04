"""One Tikhonov task of the revision study (CPU). See make_tasks_rev.py.
For every repeat: the whole lambda path; every lambda scored; the L-curve and ReSpect-rule choices recorded."""
import argparse, csv, json, os, sys, time, platform, hashlib
import numpy as np
import pinn_noise_core as C, tikhonov_core as T, ws_core as W, rev_core as R, tik_variants as TV

LAM_WIDE = np.logspace(3, -10, 53)
ap = argparse.ArgumentParser(); ap.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "-1")))
ap.add_argument("--tasks", default="tasks_rev_tik.csv"); ap.add_argument("--outdir", default="results_tik")
a = ap.parse_args()
row = list(csv.DictReader(open(a.tasks)))[a.task]
part, v, case, m, eta, r0, r1 = row["part"], row["variant"], row["case"], int(row["m"]), float(row["eta"]), int(row["rep0"]), int(row["rep1"])
od = os.path.join(a.outdir, v, case); os.makedirs(od, exist_ok=True); stem = os.path.join(od, f"task_{a.task:05d}")
if os.path.exists(stem + ".json"): print("done already"); sys.exit(0)
if part == "S":
    w, Gp0, Gpp0, tau = C.make_dma_data(m)
    ns = 800 if "_w800" in v else 200
    lt, tg, dl = T.window_grid(w, ns)
    lams = T.LAMBDAS[::2] if "_w800" in v else T.LAMBDAS
    resid = "abs" if v.endswith("_abs") else "rel"
else:
    d = R.make_data(case, m); w, Gp0, Gpp0 = d["w"], d["Gp"], d["Gpp"]
    lo, hi = np.log10(1.0 / w.max()), np.log10(1.0 / w.min()); ns = int(round((hi - lo) * W.TAU_PER_DEC)) + 1
    lt = np.linspace(lo, hi, ns); tg = 10.0 ** lt; dl = np.log(10.0) * (lt[1] - lt[0])
    lams, resid = LAM_WIDE, "rel"
t0 = time.time(); runs = []; Hs = {"lcurve": [], "respect": []}
for rep in range(r0, r1):
    eps = C.noise_eps(m, rep) if part == "S" else R.noise_eps(case, m, rep, len(w))
    Gp, Gpp = C.add_noise(Gp0, Gpp0, eta, eps)
    path, Kp, Kpp = TV.solve_path_v(w, Gp, Gpp, lt, tg, dl, lams, resid=resid)
    if part == "S":
        def sc(H):
            pos, idx = C.find_peaks_free(lt, H, 0.05); pos = np.asarray(pos); true = np.log10(tau)
            ok = len(pos) == 3 and bool(np.max(np.abs(pos - true)) <= C.TOL_DEC)
            return dict(success=bool(ok), n_found=int(len(pos)), maxerr=float(np.max(np.abs(pos - true))) if len(pos) == 3 else np.nan)
    else:
        def sc(H): return R.score(case, m, lt, H, dl)
    scs = [sc(p["H"]) for p in path]
    il, ir = T.lcurve_index(path), W.respect_index(path)
    rec = dict(rep=rep, path=[dict(lam=p["lam"], rms_rel=p["rms_rel"], eta=p["eta"], status=p["status"], success=s["success"], n_found=s["n_found"]) for p, s in zip(path, scs)])
    for name, i in (("lcurve", il), ("respect", ir)):
        rec[name] = dict(index=i, lam=path[i]["lam"], Ge=path[i]["Ge"], **scs[i]); Hs[name].append(path[i]["H"].astype(np.float32))
    runs.append(rec)
    print(f"{v} {case} m={m} eta={eta:g} rep {rep}: Lcurve {rec['lcurve']['success']} lam {rec['lcurve']['lam']:.1e} | ReSpect {rec['respect']['success']} lam {rec['respect']['lam']:.1e}", flush=True)
meta = dict(task=a.task, part=part, variant=v, case=case, m=m, spacing_dec=float(np.log10(m)), eta=eta, reps=[r0, r1], resid=resid, n_tau=ns,
            n_freq=len(w), lambdas=list(map(float, lams)), elapsed_s=time.time() - t0, host=platform.node(), job=os.environ.get("SLURM_JOB_ID", ""),
            md5={f: hashlib.md5(open(f, "rb").read()).hexdigest() for f in ("tikhonov_core.py", "tik_variants.py", "rev_core.py", "ws_core.py")})
np.savez_compressed(stem + ".npz", log10tau=lt, **{f"H_{k}": np.array(x) for k, x in Hs.items()})
json.dump(dict(meta=meta, runs=runs), open(stem + ".json", "w"), default=float)
print(f"task {a.task} done in {meta['elapsed_s']/60:.1f} min")
