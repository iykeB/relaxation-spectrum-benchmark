"""Whole-spectrum test: 90 % resolution boundary per case, method and noise level.
  python analyse_ws.py <results_tik> <results_pinn> <old_pinn_noise_results> <out>
Boundary = smallest spacing (decades) resolved in >= 90 % of runs at that and every wider spacing."""
import json, glob, sys, os, collections, numpy as np
import ws_core as W
rt, rp, old, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True)
ETAS = [0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10]; M = W.M_VALUES; SP = {m: np.log10(m) for m in M}
T = collections.defaultdict(list); P = collections.defaultdict(list)
for f in glob.glob(f"{rt}/*/task_*.json"):
    J = json.load(open(f)); mt = J["meta"]
    for r in J["runs"]: T[(mt["case"], mt["m"], round(mt["eta"], 4))].append(r)
for f in glob.glob(f"{rp}/*/task_*.json"):
    J = json.load(open(f)); mt = J["meta"]
    for r in J["runs"]: P[(mt["case"], mt["m"], round(mt["eta"], 4))].append(r)
for f in glob.glob(f"{old}/task_*.json"):                        # A0 PINN = the published noise study (anchored grid, 30k steps)
    J = json.load(open(f)); mt = J["meta"]
    if mt.get("arm") == "noise":
        for r in J["runs"]: P[("A0_original", mt["m"], round(mt["eta"], 4))].append(dict(success_mid=r["resolved_p05"], success_all=r["resolved_p05"]))
def frac(D, case, m, e, key, rule=None):
    rr = D.get((case, m, e), [])
    if not rr: return np.nan
    return np.mean([(r[rule] if rule else r)[key] for r in rr])
def boundary(D, case, e, key, rule=None):
    s = {m: frac(D, case, m, e, key, rule) for m in M}
    if any(np.isnan(v) for v in s.values()): return "…"
    ok = [m for m in M if all(s[mm] >= 0.9 for mm in M if mm >= m)]
    return f"{SP[min(ok)]:.2f}" if ok else "none"
L = ["# Whole-spectrum test: finest spacing resolved in >= 90 % of runs (decades)", "",
     "'…' = runs for that cell not finished yet; 'none' = no spacing reaches 90 %.", ""]
for key, title in (("success_mid", "Middle three modes resolved"), ("success_all", "Whole spectrum correct (all modes, no extra peaks)")):
    L += [f"## {title}", "", "| case | method | " + " | ".join(f"{100*e:g} %" for e in ETAS) + " |", "|---" * (len(ETAS) + 2) + "|"]
    for case in W.CASES:
        L.append(f"| {case} | Tikhonov, L-curve | " + " | ".join(boundary(T, case, e, key, "lcurve") for e in ETAS) + " |")
        L.append(f"| {case} | Tikhonov, ReSpect rule | " + " | ".join(boundary(T, case, e, key, "respect") for e in ETAS) + " |")
        L.append(f"| {case} | PINN | " + " | ".join(boundary(P, case, e, key) for e in ETAS) + " |")
    L.append("")
L += ["## Runs completed", ""] + [f"- {c}: Tikhonov {sum(len(v) for k, v in T.items() if k[0] == c)} / {11*(1+7*20)}, PINN {sum(len(v) for k, v in P.items() if k[0] == c)} / {11*8*20}" for c in W.CASES]
open(f"{out}/whole_spectrum_summary.md", "w").write("\n".join(L)); print("\n".join(L))
