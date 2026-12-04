"""Fig. 16 (V10, Sec. 5.6): sensitivity of the resolution boundary on Case 1 data to grid, residual weighting and penalty.
(a) PINN workflows; (b) Tikhonov workflows under both lambda rules. Reads the raw task JSON only.
  cd 09_Revision_Study && ../.venv/bin/python figs/make_fig16_sensitivity.py figs/out"""
import sys, os, json, glob, collections, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "."); import pinn_noise_core as C
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
M = list(C.M_VALUES); E = [0.0, 1.0, 2.0, 5.0]; SP = {m: np.log10(m) for m in M}
INK, MUTED = "#14213D", "#6B7684"
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif", "font.size": 10,
                     "xtick.direction": "in", "ytick.direction": "in", "axes.edgecolor": INK})
def load(pat):
    D = collections.defaultdict(list)
    for f in glob.glob(pat):
        J = json.load(open(f)); mt = J["meta"]; D[(mt["variant"], mt["m"], round(mt["eta"] * 100, 2))] += J["runs"]
    return D
P = load("results_pinn/*/A0_original/task_*.json"); T = load("results_tik/*/A0_original/task_*.json")
P0 = collections.defaultdict(list)
for f in glob.glob("../04_Noise_Study/swan_results_2026-10-09/results/task_*.json"):
    J = json.load(open(f))
    if J["meta"]["arm"] == "noise": P0[("published", J["meta"]["m"], round(J["meta"]["eta"] * 100, 2))] += [dict(success=r["resolved_p05"]) for r in J["runs"]]
def ridx(path, factor=1.05):
    rmin = path[-1]["rms_rel"]; return [i for i, q in enumerate(path) if q["rms_rel"] <= factor * rmin][0]
for f in glob.glob("../07_Tikhonov_Study/swan/results_tik/task_*.json"):
    J = json.load(open(f)); k = (J["meta"]["m"], round(J["meta"]["eta"] * 100, 2))
    for r in J["runs"]:
        T[("T_pub",) + k].append(dict(lcurve=dict(success=r["lcurve"]["resolved_p05"]), respect=dict(success=r["path"][ridx(r["path"])]["resolved"])))
P.update(P0)
def frac(runs, key=None):
    if not runs: return np.nan
    return float(np.mean([(r[key]["success"] if key else r["success"]) for r in runs]))
def bnd(D, v, e, key=None):
    s = {m: frac(D[(v, m, e)], key) for m in M}
    if any(np.isnan(x) for x in s.values()): return np.nan
    ok = [m for m in M if all(s[k] >= 0.9 for k in M if k >= m)]
    return SP[min(ok)] if ok else None
NONE = 2.25
fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.0), sharey=True, gridspec_kw=dict(wspace=0.08))
def draw(ax, rows, title):
    n = len(rows); xs = np.arange(len(E))
    for i, (lab, D, v, key, c, mk, ls) in enumerate(rows):
        off = (i - (n - 1) / 2) * 0.07
        y = [bnd(D, v, e, key) for e in E]
        xv = [x + off for x, b in zip(xs, y) if b is not None and not np.isnan(b)]; yv = [b for b in y if b is not None and not np.isnan(b)]
        ax.plot(xv, yv, ls=ls, marker=mk, ms=6, lw=1.6, color=c, label=lab)
        for x, b in zip(xs, y):
            if b is None: ax.plot(x + off, NONE, marker=mk, ms=6, color=c, mfc="white", mew=1.4)
    ax.axhspan(2.12, 2.38, color="#EEF2F6", zorder=0); ax.text(-0.35, NONE, "no spacing reaches 90 %", fontsize=7.5, color=MUTED, va="center")
    ax.set_xticks(xs); ax.set_xticklabels([f"{e:g}" for e in E]); ax.set_xlabel(r"relative noise on $G'$ and $G''$ (%)")
    ax.set_title(title, fontsize=10); ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=1)
TEAL, TEAL2, GREEN, OLIVE, PURPLE, GREY = "#0E7C7B", "#5FB3B3", "#2E8B3E", "#8A8F2A", "#7B4FA0", "#14213D"
draw(axs[0], [("published: 800 pts, true modes $\\pm$1.5 dec, abs, $\\lambda$=1e-8", P, "published", None, GREY, "o", "-"),
              ("800 pts, window, abs, $\\lambda$=1e-8", P, "P_w800_abs", None, TEAL, "o", "-"),
              ("200 pts, window, abs, $\\lambda$=1e-8", P, "P_w200_abs", None, TEAL2, "s", "--"),
              ("800 pts, window, relative, $\\lambda$=1e-8", P, "P_w800_rel", None, GREEN, "^", "-"),
              ("200 pts, window, relative, $\\lambda$=1e-8", P, "P_w200_rel", None, OLIVE, "v", "--"),
              ("800 pts, window, abs, $\\lambda$=1e-4", P, "P_w800_abs_l4", None, PURPLE, "D", ":"),
              ("800 pts, window, abs, $\\lambda$=1", P, "P_w800_abs_l0", None, "#B0457A", "P", ":"),
              ("800 pts, window, abs, $\\lambda$=100", P, "P_w800_abs_lp2", None, "#E08A2E", "X", ":")], "(a) PINN workflows")
CORAL, CORAL2, BLUE, BLUE2 = "#C8452D", "#E8957F", "#1F5BC4", "#7FA6E8"
draw(axs[1], [("L-curve, 200 pts, relative (published)", T, "T_pub", "lcurve", CORAL, "s", "-"),
              ("L-curve, 800 pts, relative", T, "T_w800_rel", "lcurve", CORAL2, "s", "--"),
              ("L-curve, 200 pts, abs (PINN weighting)", T, "T_w200_abs", "lcurve", "#8C2E1C", "s", ":"),
              ("ReSpect, 200 pts, relative (published)", T, "T_pub", "respect", BLUE, "^", "-"),
              ("ReSpect, 800 pts, relative", T, "T_w800_rel", "respect", BLUE2, "^", "--"),
              ("ReSpect, 200 pts, abs (PINN weighting)", T, "T_w200_abs", "respect", "#123A80", "^", ":")], "(b) Tikhonov workflows")
yt = [0.30, 0.48, 0.60, 0.70, 0.85, 1.00, 1.18, 1.30, 1.48, 1.70, 2.00]
axs[0].set_yticks(yt); axs[0].set_yticklabels([f"{v:.2f}" for v in yt]); axs[0].set_ylim(0.22, 2.42); axs[0].invert_yaxis()
axs[0].set_ylabel("finest spacing resolved in\n$\\geq$ 90 % of runs (decades)")
fig.savefig(f"{out}/Fig16.pdf", bbox_inches="tight"); fig.savefig(f"{out}/Fig16.png", dpi=300, bbox_inches="tight")
print("ok")
