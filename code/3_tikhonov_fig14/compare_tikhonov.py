"""Compare Tikhonov (three lambda rules) with the PINN on identical data and the identical success metric.
Written 2026-10-09 by Claude (Cowork). Reads raw JSON/NPZ only.
  python compare_tikhonov.py <results_tik> <pinn_results> <pinn_pubcfg_results> <outdir>"""
import json, glob, sys, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
tik_dir, pinn_dir, pub_dir, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True)
M = [2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 100]; SP = {m: np.log10(m) for m in M}
ETAS = [0.0, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
INK, TEAL, CORAL, MUTED = "#14213D", "#0E7C7B", "#C8452D", "#6B7684"; OI = ["#0072B2", "#D55E00", "#009E73"]
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif", "font.size": 10,
                     "xtick.direction": "in", "ytick.direction": "in"})

T = {}
for f in sorted(glob.glob(tik_dir + "/task_*.json")):
    J = json.load(open(f)); mt = J["meta"]; T[(mt["m"], round(mt["eta"] * 100, 2))] = (J, f[:-5] + ".npz")
P, Q = {}, {}
for d, store, arm in ((pinn_dir, P, "noise"), (pub_dir, Q, "pubcfg")):
    for f in sorted(glob.glob(d + "/task_*.json")):
        J = json.load(open(f)); mt = J["meta"]
        if mt["arm"] == arm: store[(mt["m"], round(mt["eta"] * 100, 2))] = (J, f[:-5] + ".npz")
assert len(T) == 88, f"only {len(T)} Tikhonov tasks"

def s_tik(k, rule):
    runs = T[k][0]["runs"]
    if rule == "any": return np.mean([r["any_lambda_resolves"] for r in runs])
    return np.mean([r[rule]["resolved_p05"] for r in runs])
def s_pinn(D, k): return np.mean([r["resolved_p05"] for r in D[k][0]["runs"]]) if k in D else np.nan

methods = [("PINN (30k steps)", lambda k: s_pinn(P, k), TEAL, "o", "-"),
           ("Tikhonov, L-curve", lambda k: s_tik(k, "lcurve"), CORAL, "s", "-"),
           ("Tikhonov, discrepancy", lambda k: s_tik(k, "discrepancy"), OI[0], "^", "-"),
           ("Tikhonov, best lambda (oracle)", lambda k: s_tik(k, "oracle"), MUTED, "D", "--")]
def boundary(fn, e, lev=0.9):
    s = {m: fn((m, e)) for m in M}
    ok = [m for m in M if all(s[mm] >= lev for mm in M if mm >= m)]
    return min(ok) if ok else None

lines = ["# Tikhonov vs PINN: success fractions (resolved / repeats) and 90 % boundary", "",
         "Tikhonov repeats: 20 noise draws (eta > 0), 1 at eta = 0 (deterministic). PINN: 20 trainings per cell.", ""]
for name, fn, *_ in methods:
    lines.append(f"## {name}")
    lines.append("| spacing | " + " | ".join(f"{e:g} %" for e in ETAS) + " |")
    lines.append("|---" * (len(ETAS) + 1) + "|")
    for m in M:
        lines.append(f"| {SP[m]:.2f} | " + " | ".join(f"{100*fn((m, e)):.0f}" for e in ETAS) + " |")
    b = [boundary(fn, e) for e in ETAS]
    lines.append("| **90 % boundary** | " + " | ".join("none" if x is None else f"{SP[x]:.2f}" for x in b) + " |"); lines.append("")
# lambda chosen and resolution window
lines.append("## Median lambda chosen (Tikhonov) and fraction of the 41-lambda grid that resolves (median over draws)")
lines.append("| spacing | eta % | L-curve lam | discrepancy lam | oracle lam | frac. of lambdas resolving |"); lines.append("|---|---|---|---|---|---|")
for m in M:
    for e in ETAS:
        runs = T[(m, e)][0]["runs"]
        lines.append(f"| {SP[m]:.2f} | {e:g} | {np.median([r['lcurve']['lam'] for r in runs]):.1e} | {np.median([r['discrepancy']['lam'] for r in runs]):.1e} | "
                     f"{np.median([r['oracle']['lam'] for r in runs]):.1e} | {np.median([r['n_lambda_resolving'] / 41 for r in runs]):.2f} |")
lines.append("")
# weights accuracy for resolved runs, m >= 4
lines.append("## Relaxation-strength error, resolved runs, spacing >= 0.60 dec (median |w - true| / true, peaks 1/2/3)")
dg = np.array([3, 2, 1.])
for rule in ("discrepancy", "lcurve"):
    for e in (0.0, 1.0, 2.0, 5.0):
        W = [r[rule]["weights"] for m in M if m >= 4 for r in T[(m, e)][0]["runs"] if r[rule]["resolved_p05"] and r[rule]["weights"]]
        if W: lines.append(f"- {rule}, {e:g} %: n = {len(W)}, " + "/".join(f"{x:.2f}" for x in np.median(np.abs(np.array(W) - dg) / dg, 0) * 100) + " %")
# PINN for reference
for e in (0.0, 1.0, 2.0, 5.0):
    W = [r["weights"] for m in M if m >= 4 for r in P[(m, e)][0]["runs"] if r["resolved_p05"] and r.get("weights")]
    lines.append(f"- PINN, {e:g} %: n = {len(W)}, " + "/".join(f"{x:.2f}" for x in np.median(np.abs(np.array(W) - dg) / dg, 0) * 100) + " %")
open(f"{out}/comparison_tikhonov_vs_pinn.md", "w").write("\n".join(lines)); print("\n".join(lines[:80]))

# Figure 1: success vs spacing at 0, 1, 2, 5 % noise
fig, axs = plt.subplots(1, 4, figsize=(11, 3.0), sharey=True)
x = [SP[m] for m in M]
for ax, e in zip(axs, (0.0, 1.0, 2.0, 5.0)):
    for name, fn, c, mk, ls in methods:
        ax.plot(x, [100 * fn((m, e)) for m in M], ls=ls, marker=mk, ms=4, lw=1.4, color=c, label=name)
    ax.set_title(f"{e:g} % noise", fontsize=10); ax.set_xlabel(r"spacing (decades)"); ax.set_ylim(-5, 105); ax.axhline(90, color=MUTED, ls=":", lw=0.8)
axs[0].set_ylabel("runs separating all three peaks (%)")
axs[-1].legend(frameon=False, fontsize=7.5, loc="lower right")
fig.savefig(f"{out}/fig_tikhonov_vs_pinn_success.pdf", bbox_inches="tight"); fig.savefig(f"{out}/fig_tikhonov_vs_pinn_success.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# Figure 2: 90 % boundary vs noise
fig, ax = plt.subplots(figsize=(5.6, 3.4))
xs = np.arange(len(ETAS))
for name, fn, c, mk, ls in methods:
    b = [boundary(fn, e) for e in ETAS]
    ax.plot(xs, [SP[v] if v else np.nan for v in b], ls=ls, marker=mk, ms=6, lw=1.5, color=c, label=name)
ax.set_xticks(xs); ax.set_xticklabels([f"{e:g}" for e in ETAS]); ax.set_xlabel("relative noise on $G'$ and $G''$ (%)")
ax.set_ylabel("smallest spacing resolved in $\\geq$90 % (dec)"); ax.set_yticks([SP[m] for m in M[:8]]); ax.set_yticklabels([f"{SP[m]:.2f}" for m in M[:8]], fontsize=8)
ax.legend(frameon=False, fontsize=7.5); ax.text(7, 1.4, "no point = no spacing\nreaches 90 %", fontsize=7, color=MUTED, ha="right")
fig.savefig(f"{out}/fig_boundary_vs_noise.pdf", bbox_inches="tight"); fig.savefig(f"{out}/fig_boundary_vs_noise.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# Figure 3: example spectra, first draw, 0.48 and 0.60 dec at 0 % and 2 %
fig, axs = plt.subplots(2, 2, figsize=(8, 4.6), sharey=True)
for i, m in enumerate((3, 4)):
    for j, e in enumerate((0.0, 2.0)):
        ax = axs[i, j]; z = np.load(T[(m, e)][1]); lt = z["log10tau"]
        for key, c, lab in (("H_lcurve", CORAL, "Tikhonov, L-curve"), ("H_discrepancy", OI[0], "Tikhonov, discrepancy")):
            H = z[key][0]; ax.plot(lt, H / H.max(), color=c, lw=1.2, label=lab)
        zp = np.load(P[(m, e)][1]); Hp = zp["H"][0]; ax.plot(zp["log10tau"], Hp / Hp.max(), color=TEAL, lw=1.2, label="PINN")
        for t, c in zip(np.log10(T[(m, e)][0]["meta"]["tau"]), OI): ax.axvline(t, color=c, ls="--", lw=0.7)
        ax.set_xlim(np.log10(m) - 1, 3 * np.log10(m) + 1); ax.set_title(f"{SP[m]:.2f} decades, {e:g} % noise", fontsize=9)
        if i == 1: ax.set_xlabel(r"$\log_{10}\tau$")
axs[0, 0].legend(frameon=False, fontsize=7); axs[0, 0].set_ylabel("H (norm.)"); axs[1, 0].set_ylabel("H (norm.)")
fig.tight_layout(); fig.savefig(f"{out}/fig_example_spectra_tik_vs_pinn.pdf", bbox_inches="tight"); fig.savefig(f"{out}/fig_example_spectra_tik_vs_pinn.png", dpi=300, bbox_inches="tight"); plt.close(fig)
print("figures written")
