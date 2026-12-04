"""ReSpect's own lambda rule applied to the saved Tikhonov paths (no new inversions).
Takeh & Shanbhag (2013), Appl. Rheol. 23, 24628, Sec. 2.1: lambda_C such that rho(lambda_C) = 1.05 rho(lambda_min),
lambda_min being the smallest lambda of the sweep; rho is the data residual norm.
Each saved path holds, for all 41 lambdas (1e2 .. 1e-8), the RMS relative residual (proportional to rho) and the
peak-finder result scored exactly as for the PINN, so the rule is applied by reading the path.
On the discrete grid, lambda_C is the largest lambda with rho <= factor x rho(lambda_min).
  python respect_rule_analysis.py swan/results_tik ../04_Noise_Study/swan_results_2026-10-09/results analysis_respect"""
import json, glob, sys, os
import numpy as np

tik_dir, pinn_dir, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
M = [2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 100]
SP = {m: np.log10(m) for m in M}
ETAS = [0.0, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]

T = {}
for f in sorted(glob.glob(tik_dir + "/task_*.json")):
    J = json.load(open(f)); mt = J["meta"]; T[(mt["m"], round(mt["eta"] * 100, 2))] = J
P = {}
for f in sorted(glob.glob(pinn_dir + "/task_*.json")):
    J = json.load(open(f)); mt = J["meta"]
    if mt["arm"] == "noise": P[(mt["m"], round(mt["eta"] * 100, 2))] = J
assert len(T) == 88, len(T)


def respect_index(path, factor=1.05, n_drop_small=0):
    """path ordered large -> small lambda. n_drop_small > 0 truncates the sweep (sensitivity to lambda_min)."""
    p = path[:len(path) - n_drop_small] if n_drop_small else path
    rmin = p[-1]["rms_rel"]
    ok = [i for i, q in enumerate(p) if q["rms_rel"] <= factor * rmin]
    return ok[0]


def frac(k, rule, **kw):
    runs = T[k]["runs"]
    if rule == "lcurve":
        return np.mean([r["lcurve"]["resolved_p05"] for r in runs])
    if rule == "pinn":
        return np.mean([r["resolved_p05"] for r in P[k]["runs"]]) if k in P else np.nan
    return np.mean([r["path"][respect_index(r["path"], **kw)]["resolved"] for r in runs])


def lam_med(k, rule, **kw):
    runs = T[k]["runs"]
    if rule == "lcurve":
        return np.median([r["lcurve"]["lam"] for r in runs])
    return np.median([r["path"][respect_index(r["path"], **kw)]["lam"] for r in runs])


def boundary(fn, e, lev=0.9):
    s = {m: fn((m, e)) for m in M}
    ok = [m for m in M if all(s[mm] >= lev for mm in M if mm >= m)]
    return min(ok) if ok else None


def fmt(b):
    return "none" if b is None else f"{SP[b]:.2f}"


variants = [
    ("PINN (30k steps)", lambda k: frac(k, "pinn")),
    ("Tikhonov, L-curve (max. curvature)", lambda k: frac(k, "lcurve")),
    ("Tikhonov, ReSpect rule 1.05", lambda k: frac(k, "respect")),
    ("  sensitivity: factor 1.02", lambda k: frac(k, "respect", factor=1.02)),
    ("  sensitivity: factor 1.10", lambda k: frac(k, "respect", factor=1.10)),
    ("  sensitivity: lambda_min = 1e-7 (sweep cut 4 points)", lambda k: frac(k, "respect", n_drop_small=4)),
    ("  sensitivity: lambda_min = 1e-6 (sweep cut 8 points)", lambda k: frac(k, "respect", n_drop_small=8)),
]
L = ["# ReSpect lambda rule vs L-curve vs PINN (same data, same success metric)", "",
     "90 % boundary = smallest spacing (decades) resolved in >= 90 % of runs, at that and every wider spacing.", "",
     "| method | " + " | ".join(f"{e:g} %" for e in ETAS) + " |", "|---" * (len(ETAS) + 1) + "|"]
for name, fn in variants:
    L.append(f"| {name} | " + " | ".join(fmt(boundary(fn, e)) for e in ETAS) + " |")
L += ["", "## Success fraction (%) by spacing, ReSpect rule 1.05", "",
      "| spacing | " + " | ".join(f"{e:g} %" for e in ETAS) + " |", "|---" * (len(ETAS) + 1) + "|"]
for m in M:
    L.append(f"| {SP[m]:.2f} | " + " | ".join(f"{100 * frac((m, e), 'respect'):.0f}" for e in ETAS) + " |")
L += ["", "## Median lambda chosen", "", "| spacing | eta % | L-curve | ReSpect 1.05 |", "|---|---|---|---|"]
for m in (3, 4, 5, 10):
    for e in ETAS:
        L.append(f"| {SP[m]:.2f} | {e:g} | {lam_med((m, e), 'lcurve'):.1e} | {lam_med((m, e), 'respect'):.1e} |")
# residual plateau at the small-lambda end (is lambda_min = 1e-8 small enough?)
L += ["", "## Residual plateau check: rms(1e-7) / rms(1e-8), median over runs", ""]
for e in ETAS:
    r = [run["path"][-5]["rms_rel"] / run["path"][-1]["rms_rel"] for m in M for run in T[(m, e)]["runs"]]
    L.append(f"- {e:g} %: {np.median(r):.4f} (max {np.max(r):.4f})")
open(f"{out}/respect_rule_vs_lcurve.md", "w").write("\n".join(L))
print("\n".join(L))

# figure: 90 % boundary vs noise
import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 10, "xtick.direction": "in", "ytick.direction": "in"})
fig, ax = plt.subplots(figsize=(5.8, 3.5)); xs = np.arange(len(ETAS))
for (name, fn), c, mk in zip(variants[:3], ("#0E7C7B", "#C8452D", "#1F5FBF"), ("o", "s", "^")):
    b = [boundary(fn, e) for e in ETAS]
    ax.plot(xs, [SP[v] if v else np.nan for v in b], marker=mk, ms=6, lw=1.5, color=c, label=name.strip())
ax.set_xticks(xs); ax.set_xticklabels([f"{e:g}" for e in ETAS]); ax.set_xlabel("relative noise on $G'$ and $G''$ (%)")
ax.set_ylabel("finest spacing resolved in $\\geq$90 % (dec)"); ax.set_yticks([SP[m] for m in M[:8]])
ax.set_yticklabels([f"{SP[m]:.2f}" for m in M[:8]], fontsize=8); ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.text(7.2, 0.35, "PINN: no spacing\nreaches 90 % at 5 and 10 %", fontsize=7, color="#6B7684", ha="right")
fig.savefig(f"{out}/fig_boundary_pinn_lcurve_respect.png", dpi=300, bbox_inches="tight"); fig.savefig(f"{out}/fig_boundary_pinn_lcurve_respect.pdf", bbox_inches="tight")
