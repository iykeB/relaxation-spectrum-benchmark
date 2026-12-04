"""Whole spectrum test, figure and tables for the advisor meeting (cases A0, A1, B1, B2; D excluded).
(a) layout of the test spectra; (b) resolution limit vs noise, Tikhonov with the ReSpect lambda rule; (c) same for the PINN.
Style copied from 07_Tikhonov_Study/make_pinn_vs_lcurve_figure.py. Raw JSON only. Written 2026-11-05 (Claude).
  python make_ws_figure.py <results_tik> <results_pinn> <old_pinn_noise_results> <out>"""
import json, glob, sys, collections, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
rt, rp, old, out = sys.argv[1:5]
M = [2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 100]; SP = {m: np.log10(m) for m in M}
ETAS = [0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10]
CASES = ["A0_original", "A1_fixed", "B1_anchors1", "B2_anchors2"]
LAB = {"A0_original": "Case 1  original (moving window)", "A1_fixed": "Case 2  fixed window",
       "B1_anchors1": "Case 3  + 1 fixed mode per side", "B2_anchors2": "Case 4  + 2 fixed modes per side"}
CNO = {"A0_original": "Case 1", "A1_fixed": "Case 2", "B1_anchors1": "Case 3", "B2_anchors2": "Case 4"}
INK, TEAL, CORAL, MUTED, GOLD = "#14213D", "#0E7C7B", "#C8452D", "#6B7684", "#B07D12"
COL = {"A0_original": MUTED, "A1_fixed": INK, "B1_anchors1": TEAL, "B2_anchors2": CORAL}
MK = {"A0_original": "o", "A1_fixed": "s", "B1_anchors1": "^", "B2_anchors2": "D"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif", "font.size": 10,
                     "xtick.direction": "in", "ytick.direction": "in", "axes.edgecolor": INK})
T = collections.defaultdict(list); P = collections.defaultdict(list)
for f in glob.glob(f"{rt}/*/task_*.json"):
    J = json.load(open(f)); mt = J["meta"]
    if mt["case"] in CASES: T[(mt["case"], mt["m"], round(mt["eta"], 4))] += J["runs"]
for f in glob.glob(f"{rp}/*/task_*.json"):
    J = json.load(open(f)); mt = J["meta"]
    if mt["case"] in CASES: P[(mt["case"], mt["m"], round(mt["eta"], 4))] += J["runs"]
for f in glob.glob(f"{old}/task_*.json"):                        # A0 PINN = the published noise study
    J = json.load(open(f)); mt = J["meta"]
    if mt.get("arm") == "noise":
        P[("A0_original", mt["m"], round(mt["eta"], 4))] += [dict(success_mid=r["resolved_p05"]) for r in J["runs"]]
def frac(D, c, m, e, rule=None):
    rr = D[(c, m, e)]; assert rr, (c, m, e)
    return np.mean([(r[rule] if rule else r)["success_mid"] for r in rr])
def bnd(D, c, e, rule=None):
    s = {m: frac(D, c, m, e, rule) for m in M}; ok = [m for m in M if all(s[k] >= 0.9 for k in M if k >= m)]
    return SP[min(ok)] if ok else None
B = {(meth, c): [bnd(D, c, e, rule) for e in ETAS] for meth, D, rule in
     (("lcurve", T, "lcurve"), ("respect", T, "respect"), ("pinn", P, None)) for c in CASES}

fig, axs = plt.subplots(1, 3, figsize=(10.4, 2.75), gridspec_kw=dict(width_ratios=[1.15, 1, 1], wspace=0.30))
# (a) layout of the test spectrum (Case 4 drawn, spacing 0.6 decades)
ax = axs[0]; C0, D0 = 2.0, 0.6
ax.axvspan(C0 - 7, C0 + 7, color="#EEF2F6", zorder=0)
for x, g in ((C0 - 4, 2), (C0 + 4, 2)): ax.vlines(x, 0, g, color=TEAL, lw=2.2)
for x, g in ((C0 - 5, 1), (C0 + 5, 1)): ax.vlines(x, 0, g, color=CORAL, lw=2.2)
for x, g in zip((C0 - D0, C0, C0 + D0), (3, 2, 1)): ax.vlines(x, 0, g, color=INK, lw=2.2)
ax.annotate("", xy=(C0 - D0, 3.25), xytext=(C0, 3.25), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.9))
ax.text(C0 - 0.3, 3.42, r"spacing $\Delta$ varied", ha="center", fontsize=7.5, color=INK)
ax.text(C0 - 4.5, 2.2, "fixed\n(Cases 3, 4)", ha="center", fontsize=7, color=TEAL)
ax.text(C0 + 5.2, 1.15, "fixed\n(Case 4)", ha="center", fontsize=7, color=CORAL)
ax.text(C0, -0.62, "fixed data window, 14 decades (Cases 2 to 4)", ha="center", fontsize=7, color=MUTED)
ax.set_xlim(C0 - 7.4, C0 + 7.4); ax.set_ylim(-0.9, 4.0); ax.set_yticks([0, 1, 2, 3])
ax.set_xlabel(r"$\log_{10}\tau$"); ax.set_ylabel(r"$\Delta G_i$ (MPa)"); ax.set_title("(a) test spectra", fontsize=10)
# (b, c) resolution limit vs noise
xs = np.arange(len(ETAS)); NONE = 2.20; JIT = dict(zip(CASES, (-0.18, -0.06, 0.06, 0.18)))
for ax, meth, title in ((axs[1], "respect", "(b) Tikhonov, ReSpect rule"), (axs[2], "pinn", "(c) PINN")):
    ax.axhspan(2.11, 2.29, color="#EEF2F6", zorder=0); ax.text(-0.35, NONE, "none reaches 90 %", fontsize=7, color=MUTED, va="center")
    for c in CASES:
        y = [NONE if v is None else v for v in B[(meth, c)]]
        ax.plot(xs + JIT[c], y, marker=MK[c], ms=5, lw=1.4, color=COL[c], ls="--" if c == "A0_original" else "-",
                mfc="white" if c == "A0_original" else COL[c], label=LAB[c])
    yt = [0.30, 0.48, 0.60, 0.70, 0.85, 1.00, 1.18, 1.48, 2.00]; ax.set_yticks(yt); ax.set_yticklabels([f"{v:.2f}" for v in yt])
    ax.set_ylim(0.22, 2.31); ax.invert_yaxis(); ax.set_xticks(xs); ax.set_xticklabels([f"{100*e:g}" for e in ETAS], fontsize=8)
    ax.set_xlabel(r"relative noise $\eta$ (%)"); ax.set_title(title, fontsize=10)
axs[1].set_ylabel("resolution limit (decades)")
h, l = axs[1].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=8, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.21))
fig.savefig(f"{out}/fig_whole_spectrum.pdf", bbox_inches="tight"); fig.savefig(f"{out}/fig_whole_spectrum.png", dpi=300, bbox_inches="tight")

# tables (LaTeX rows) and a plain text check
fmt = lambda v: "none" if v is None else f"{v:.2f}"
MN = {"lcurve": "Tikhonov, L-curve", "respect": "Tikhonov, ReSpect rule", "pinn": "PINN"}
rows = []
for c in CASES:
    for i, meth in enumerate(("lcurve", "respect", "pinn")):
        rows.append((CNO[c] if i == 0 else "") + " & " + MN[meth] + " & " + " & ".join(fmt(v) for v in B[(meth, c)]) + r" \\")
    rows.append(r"\addlinespace[2pt]")
open(f"{out}/table_rows.tex", "w").write("\n".join(rows[:-1]) + "\n")
for k, v in B.items(): print(k, [fmt(z) for z in v])
