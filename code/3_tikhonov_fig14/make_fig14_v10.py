"""Fig. 14 (V10): PINN vs Tikhonov with two lambda rules (L-curve max. curvature; ReSpect 1.05 rule) on identical data.
(a) 90 % boundary vs noise; (b) success vs spacing at 1 and 2 % noise. Reads the saved Tikhonov paths and PINN runs only.
  python make_fig14_v10.py ../../07_Tikhonov_Study/swan/results_tik ../../04_Noise_Study/swan_results_2026-10-09/results out"""
import json, glob, sys, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
tik, pinn, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
M = [2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 100]; E = [0.0, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]; SP = {m: np.log10(m) for m in M}
INK, TEAL, CORAL, BLUE, MUTED = "#14213D", "#0E7C7B", "#C8452D", "#1F5BC4", "#6B7684"
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif", "font.size": 10,
                     "xtick.direction": "in", "ytick.direction": "in", "axes.edgecolor": INK})
T, P = {}, {}
for f in glob.glob(tik + "/task_*.json"):
    J = json.load(open(f)); T[(J["meta"]["m"], round(J["meta"]["eta"] * 100, 2))] = J["runs"]
for f in glob.glob(pinn + "/task_*.json"):
    J = json.load(open(f))
    if J["meta"]["arm"] == "noise": P[(J["meta"]["m"], round(J["meta"]["eta"] * 100, 2))] = J["runs"]
assert len(T) == 88
def ridx(path, factor=1.05):
    rmin = path[-1]["rms_rel"]; return [i for i, q in enumerate(path) if q["rms_rel"] <= factor * rmin][0]
fp = lambda k: np.mean([r["resolved_p05"] for r in P[k]])
fl = lambda k: np.mean([r["lcurve"]["resolved_p05"] for r in T[k]])
fr = lambda k: np.mean([r["path"][ridx(r["path"])]["resolved"] for r in T[k]])
def bnd(fn, e):
    s = {m: fn((m, e)) for m in M}; ok = [m for m in M if all(s[k] >= 0.9 for k in M if k >= m)]
    return SP[min(ok)] if ok else None
METH = (("PINN", fp, TEAL, "o"), ("Tikhonov, L-curve rule", fl, CORAL, "s"), ("Tikhonov, ReSpect rule", fr, BLUE, "^"))
fig, axs = plt.subplots(1, 2, figsize=(10.0, 3.8), gridspec_kw=dict(width_ratios=[1.05, 1], wspace=0.34))
ax = axs[0]; xs = np.arange(len(E)); NONE = 1.45; res = {}
for name, fn, c, mk in METH:
    y = [bnd(fn, e) for e in E]; res[name] = y
    xv = [x for x, v in zip(xs, y) if v is not None]; yv = [v for v in y if v is not None]
    ax.plot(xv, yv, marker=mk, ms=6.5, lw=2.0, color=c, label=name)
    for x, v in zip(xs, y):
        if v is None: ax.plot(x, NONE, marker=mk, ms=6.5, color=c, mfc="white", mew=1.6)
ax.axhspan(1.38, 1.52, color="#EEF2F6", zorder=0); ax.text(-0.3, NONE, "no spacing reaches 90 %", fontsize=7.5, color=MUTED, va="center")
yt = [0.30, 0.48, 0.60, 0.70, 0.85, 1.00, 1.18, 1.30]; ax.set_yticks(yt); ax.set_yticklabels([f"{v:.2f}" for v in yt]); ax.set_ylim(0.22, 1.55); ax.invert_yaxis()
ax.set_xticks(xs); ax.set_xticklabels([f"{e:g}" for e in E]); ax.set_xlabel(r"relative noise on $G'$ and $G''$ (%)")
ax.set_ylabel("finest spacing resolved in\n$\\geq$ 90 % of runs (decades)"); ax.set_title("(a) resolution boundary vs noise", fontsize=10)
ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0.0, 0.15))
ax = axs[1]; x = [SP[m] for m in M]
for name, fn, c, mk in METH:
    for e, ls in ((1.0, "-"), (2.0, "--")):
        ax.plot(x, [100 * fn((m, e)) for m in M], ls=ls, marker=mk, ms=3.5, lw=1.5, color=c, label=f"{name}, {e:g} %")
ax.axhline(90, color=MUTED, ls=":", lw=0.8); ax.set_ylim(-5, 105); ax.set_xlabel(r"mode spacing (decades), $\log_{10} m$")
ax.set_ylabel("runs separating all three peaks (%)"); ax.set_title("(b) success vs spacing, 1 and 2 % noise", fontsize=10)
ax.legend(frameon=False, fontsize=6.5, loc="lower right")
fig.savefig(f"{out}/Fig14.pdf", bbox_inches="tight"); fig.savefig(f"{out}/Fig14.png", dpi=300, bbox_inches="tight")
for k, v in res.items(): print(k, [None if z is None else round(z, 2) for z in v])
for e in (0.0, 1.0, 2.0, 5.0):
    print(f"{e}%", "PINN", [int(round(100*fp((m, e)))) for m in M], "| L", [int(round(100*fl((m, e)))) for m in M], "| R", [int(round(100*fr((m, e)))) for m in M])
