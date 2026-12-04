"""Analysis of the MTDM revision study (editor comment 4). Reads the raw task JSON only.
  python analyze_rev.py   (run from 09_Revision_Study; writes analysis_rev/summary.md)
Boundary = smallest spacing resolved in >= 90 % of runs, at that and every wider spacing (as in the paper)."""
import json, glob, os, collections
import numpy as np
import rev_core as R
import pinn_noise_core as C
OUT = "analysis_rev"; os.makedirs(OUT, exist_ok=True)
ETAS = [0.0, 1.0, 2.0, 5.0]
M = list(C.M_VALUES)

def load(pattern):
    D = collections.defaultdict(list)
    for f in glob.glob(pattern):
        J = json.load(open(f)); mt = J["meta"]
        D[(mt.get("variant", "orig"), mt.get("case", "A0_original"), mt["m"], round(mt["eta"] * 100, 2))] += J["runs"]
    return D

P = load("results_pinn/*/*/task_*.json"); T = load("results_tik/*/*/task_*.json")
# baselines from the published studies
P0 = collections.defaultdict(list)
for f in glob.glob("../04_Noise_Study/swan_results_2026-10-09/results/task_*.json"):
    J = json.load(open(f))
    if J["meta"]["arm"] == "noise":
        P0[(J["meta"]["m"], round(J["meta"]["eta"] * 100, 2))] += [dict(success=r["resolved_p05"]) for r in J["runs"]]
T0 = collections.defaultdict(list)
def ridx(path, factor=1.05):
    rmin = path[-1]["rms_rel"]; return [i for i, q in enumerate(path) if q["rms_rel"] <= factor * rmin][0]
for f in glob.glob("../07_Tikhonov_Study/swan/results_tik/task_*.json"):
    J = json.load(open(f)); k = (J["meta"]["m"], round(J["meta"]["eta"] * 100, 2))
    for r in J["runs"]:
        T0[k].append(dict(lcurve=r["lcurve"]["resolved_p05"], respect=r["path"][ridx(r["path"])]["resolved"]))

def frac(runs, key=None):
    if not runs: return np.nan
    v = [(r[key]["success"] if isinstance(r[key], dict) else r[key]) if key else r["success"] for r in runs]
    return float(np.mean(v))

def boundary(fn, ms):
    s = {m: fn(m) for m in ms}
    if any(np.isnan(x) for x in s.values()): return "…"
    ok = [m for m in ms if all(s[k] >= 0.9 for k in ms if k >= m)]
    return f"{np.log10(min(ok)):.2f}" if ok else "none"

L = ["# Revision study (editor comment 4): results", "", "Boundary = finest spacing (decades) resolved in >= 90 % of runs, at that and every wider spacing. '…' = not finished.", ""]
# ---------- Part S
L += ["## Part S: Case 1 data, grid / residual / penalty swaps", "", "| workflow | grid | residuals | lambda | 0 % | 1 % | 2 % | 5 % |", "|---|---|---|---|---|---|---|---|"]
L.append("| PINN (published) | 800, true modes +/- 1.5 dec | abs, w=10 | 1e-8 | " + " | ".join(boundary(lambda m: frac(P0[(m, e)]), M) for e in ETAS) + " |")
for v, g, rs, lm in (("P_w800_abs", "800, window", "abs, w=10", "1e-8"), ("P_w200_abs", "200, window", "abs, w=10", "1e-8"),
                     ("P_w800_rel", "800, window", "relative", "1e-8"), ("P_w200_rel", "200, window", "relative", "1e-8"),
                     ("P_w800_abs_l6", "800, window", "abs, w=10", "1e-6"), ("P_w800_abs_l4", "800, window", "abs, w=10", "1e-4"),
                     ("P_w800_abs_l0", "800, window", "abs, w=10", "1"), ("P_w800_abs_lp2", "800, window", "abs, w=10", "100")):
    L.append(f"| PINN {v} | {g} | {rs} | {lm} | " + " | ".join(boundary(lambda m: frac(P[(v, 'A0_original', m, e)]), M) for e in ETAS) + " |")
for rule in ("lcurve", "respect"):
    L.append(f"| Tikhonov {rule} (published) | 200, window | relative | rule | " + " | ".join(boundary(lambda m: frac(T0[(m, e)], rule), M) for e in ETAS) + " |")
    for v, g, rs in (("T_w800_rel", "800, window", "relative"), ("T_w200_abs", "200, window", "abs, w=10")):
        L.append(f"| Tikhonov {rule} {v} | {g} | {rs} | rule | " + " | ".join(boundary(lambda m: frac(T[(v, 'A0_original', m, e)], rule), M) for e in ETAS) + " |")
L.append("")
# success fractions at the key spacings
L += ["### Part S success (%) at 0.48 / 0.60 / 0.70 decades", "", "| workflow | " + " | ".join(f"{e:g} %" for e in ETAS) + " |", "|---|" + "---|" * len(ETAS)]
def cell(fn): return "/".join("…" if np.isnan(fn(m)) else f"{100*fn(m):.0f}" for m in (3, 4, 5))
L.append("| PINN published | " + " | ".join(cell(lambda m: frac(P0[(m, e)])) for e in ETAS) + " |")
for v in ("P_w800_abs", "P_w200_abs", "P_w800_rel", "P_w200_rel", "P_w800_abs_l6", "P_w800_abs_l4", "P_w800_abs_l0", "P_w800_abs_lp2"):
    L.append(f"| {v} | " + " | ".join(cell(lambda m: frac(P[(v, 'A0_original', m, e)])) for e in ETAS) + " |")
for rule in ("lcurve", "respect"):
    L.append(f"| Tik {rule} published | " + " | ".join(cell(lambda m: frac(T0[(m, e)], rule)) for e in ETAS) + " |")
    for v in ("T_w800_rel", "T_w200_abs"):
        L.append(f"| Tik {rule} {v} | " + " | ".join(cell(lambda m: frac(T[(v, 'A0_original', m, e)], rule)) for e in ETAS) + " |")
L.append("")
# ---------- Part C
L += ["## Part C: broader spectra on the fixed 14 decade window", ""]
methods = [("PINN, lambda 1e-8", P, "PC_base", None), ("PINN, lambda 1e-4", P, "PC_l4", None), ("PINN, lambda 1", P, "PC_l0", None), ("PINN, lambda 100", P, "PC_lp2", None),
           ("Tikhonov, L-curve", T, "T_C", "lcurve"), ("Tikhonov, ReSpect", T, "T_C", "respect")]
def stat(runs, key, f):
    if not runs: return np.nan
    vals = [(r[key] if key else r).get(f, np.nan) for r in runs]
    vals = [x for x in vals if x is not None]
    return float(np.nanmedian(vals)) if f == "rel_L2" else float(np.nanmean(vals))
for case in ("LN1_w043", "LN1_w150"):
    L += [f"### {case} (one log-normal peak): success % / mean extra peaks / median rel. L2 error / median position error (dec)", "", "| method | " + " | ".join(f"{e:g} %" for e in ETAS) + " |", "|---|" + "---|" * len(ETAS)]
    for name, D, v, key in methods:
        cs = []
        for e in ETAS:
            runs = D.get((v, case, 1, e), [])
            cs.append("…" if not runs else f"{100*frac(runs, key):.0f} / {stat(runs, key, 'n_extra'):.2f} / {stat(runs, key, 'rel_L2'):.3f} / {np.nanmedian([(r[key] if key else r)['maxerr'] for r in runs]):.3f}")
        L.append(f"| {name} | " + " | ".join(cs) + " |")
    L.append("")
for case, ms in (("LN2", R.M_LN2), ("U_mid", M), ("U_end", M)):
    L += [f"### {case}: boundary (decades)", "", "| method | " + " | ".join(f"{e:g} %" for e in ETAS) + " |", "|---|" + "---|" * len(ETAS)]
    for name, D, v, key in methods:
        if v in ("PC_l4", "PC_l0", "PC_lp2") and case != "LN2": continue
        L.append(f"| {name} | " + " | ".join(boundary(lambda m: frac(D.get((v, case, m, e), []), key), ms) for e in ETAS) + " |")
    L.append("")
    L += [f"#### {case}: success % by spacing", "", "| method, noise | " + " | ".join(f"{np.log10(m):.2f}" for m in ms) + " |", "|---|" + "---|" * len(ms)]
    for name, D, v, key in methods:
        if v in ("PC_l4", "PC_l0", "PC_lp2") and case != "LN2": continue
        for e in ETAS:
            L.append(f"| {name}, {e:g} % | " + " | ".join("…" if not D.get((v, case, m, e)) else f"{100*frac(D[(v, case, m, e)], key):.0f}" for m in ms) + " |")
    L.append("")
# Case D: PC_l4 here vs base from the whole-spectrum study
W = collections.defaultdict(list)
for f in glob.glob("../08_WholeSpectrum_Study/results_pinn/D_background/task_*.json"):
    J = json.load(open(f)); W[(J["meta"]["m"], round(J["meta"]["eta"] * 100, 2))] += J["runs"]
L += ["### D_background (three modes on a broad log-normal background)", ""]
if W:
    k0 = next(iter(W)); L.append(f"whole-spectrum PINN run fields: {sorted(W[k0][0].keys())}"); L.append("")
L += ["| method | " + " | ".join(f"{e:g} %" for e in ETAS) + " |", "|---|" + "---|" * len(ETAS)]
for v, lab in (("PC_l4", "1e-4"), ("PC_l0", "1"), ("PC_lp2", "100")):
    L.append(f"| PINN, lambda {lab} (success %, by spacing 0.30..2.00) | " + " | ".join(
        "/".join("…" if not P.get((v, "D_background", m, e)) else f"{100*frac(P[(v, 'D_background', m, e)]):.0f}" for m in M) for e in ETAS) + " |")
    L.append(f"| PINN, lambda {lab} boundary | " + " | ".join(boundary(lambda m: frac(P.get((v, "D_background", m, e), [])), M) for e in ETAS) + " |")
    L.append(f"| PINN, lambda {lab} mean extra peaks | " + " | ".join("…" if not any(P.get((v, "D_background", m, e)) for m in M) else f"{np.nanmean([stat(P[(v,'D_background',m,e)], None, 'n_extra') for m in M if P.get((v,'D_background',m,e))]):.2f}" for e in ETAS) + " |")
# whole-spectrum study (published settings, lambda 1e-8) and Tikhonov on Case D, same data and scoring of the middle three modes
def fw(runs, key=None): return float(np.mean([(r[key] if key else r)["success_all"] for r in runs])) if runs else np.nan
TW = collections.defaultdict(list)
for f in glob.glob("../08_WholeSpectrum_Study/results/D_background/task_*.json"):
    J = json.load(open(f)); TW[(J["meta"]["m"], round(J["meta"]["eta"] * 100, 2))] += J["runs"]
L.append("| PINN, lambda 1e-8 (whole-spectrum study) success % | " + " | ".join("/".join(f"{100*fw(W[(m, e)]):.0f}" for m in M) for e in ETAS) + " |")
for rule in ("lcurve", "respect"):
    L.append(f"| Tikhonov {rule} (whole-spectrum study) success % | " + " | ".join("/".join(f"{100*fw(TW[(m, e)], rule):.0f}" for m in M) for e in ETAS) + " |")
    L.append(f"| Tikhonov {rule} boundary | " + " | ".join(boundary(lambda m: fw(TW[(m, e)], rule), M) for e in ETAS) + " |")
L.append("")
n_p = sum(len(v) for v in P.values()); n_t = sum(len(v) for v in T.values())
L += ["## Progress", "", f"- PINN runs: {n_p} (tasks {len(glob.glob("results_pinn/*/*/task_*.json"))} / 732)", f"- Tikhonov runs: {n_t} (tasks {len(glob.glob('results_tik/*/*/task_*.json'))} / 642)"]
open(f"{OUT}/summary.md", "w").write("\n".join(L) + "\n"); print("\n".join(L[-3:]))
