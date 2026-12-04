# ============================================================
# HCC Cell 4 v3 — Intro figure: equal-size 3-panel row, bold labels
# ============================================================

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pickle

with open("all_results.pkl", "rb") as f:
    all_results = pickle.load(f)

plt.rcParams.update({
    "figure.dpi"         : 150,
    "font.family"        : "serif",
    "font.serif"         : ["DejaVu Serif"],
    "mathtext.fontset"   : "stix",
    "font.size"          : 11,
    "axes.titlesize"     : 12,
    "axes.titleweight"   : "bold",
    "axes.labelsize"     : 12,
    "axes.labelweight"   : "bold",
    "xtick.labelsize"    : 10,
    "ytick.labelsize"    : 10,
    "legend.fontsize"    : 9,
    "legend.framealpha"  : 0.9,
    "legend.edgecolor"   : "0.7",
    "axes.linewidth"     : 1.0,
    "xtick.major.width"  : 1.0,
    "ytick.major.width"  : 1.0,
    "xtick.minor.width"  : 0.6,
    "ytick.minor.width"  : 0.6,
    "xtick.direction"    : "in",
    "ytick.direction"    : "in",
    "xtick.top"          : True,
    "ytick.right"        : True,
    "lines.linewidth"    : 1.6,
    "lines.markersize"   : 4,
})

C_DATA    = "black"
C_FIT_GP  = "#0072B2"
C_FIT_GPP = "#D55E00"
C_SPEC    = "#0072B2"
PEAK_COLORS = ["#0072B2", "#D55E00", "#009E73"]

m_intro = 10
r = all_results[m_intro]

fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.6), constrained_layout=True)

# (a) Storage modulus
ax = axs[0]
ax.semilogx(r["omega"], r["Gp_data"], ".", color=C_DATA, ms=3, label="Data")
ax.semilogx(r["omega"], r["Gp_pred"], "-", color=C_FIT_GP, lw=1.6, label="PINN fit")
ax.set_xlabel(r"$\omega$ (rad s$^{-1}$)")
ax.set_ylabel(r"$\mathbf{G^{\prime}}$ (Pa)", fontsize=13)
ax.set_title("(a) Storage modulus")
ax.legend(fontsize=9)
ax.grid(True, which="major", ls="--", lw=0.3, alpha=0.4)
ax.xaxis.set_minor_locator(ticker.LogLocator(subs="all", numticks=10))

# (b) Loss modulus
ax = axs[1]
ax.semilogx(r["omega"], r["Gpp_data"], ".", color=C_DATA, ms=3, label="Data")
ax.semilogx(r["omega"], r["Gpp_pred"], "-", color=C_FIT_GPP, lw=1.6, label="PINN fit")
ax.set_xlabel(r"$\omega$ (rad s$^{-1}$)")
ax.set_ylabel(r"$\mathbf{G^{\prime\prime}}$ (Pa)", fontsize=13)
ax.set_title("(b) Loss modulus")
ax.legend(fontsize=9)
ax.grid(True, which="major", ls="--", lw=0.3, alpha=0.4)
ax.xaxis.set_minor_locator(ticker.LogLocator(subs="all", numticks=10))

# (c) Relaxation spectrum — same panel size as (a) and (b)
ax = axs[2]
H_norm = r["H"] / r["H"].max()
ax.plot(r["log10tau"], H_norm, "-", color=C_SPEC, lw=1.6, label=r"Learned $H(\tau)$")
for log_t, c in zip(r["peaks_true"], PEAK_COLORS):
    ax.axvline(x=log_t, color=c, ls="--", lw=1.0)
ax.set_xlabel(r"$\log_{10}(\tau)$")
ax.set_ylabel(r"$\mathbf{H}$ (norm.)", fontsize=13)
ax.set_title("(c) Relaxation spectrum")
ax.legend(fontsize=9)
ax.grid(True, which="major", ls="--", lw=0.3, alpha=0.4)

fig.suptitle(f"$m={m_intro}$  (1.00 decade spacing)",
             fontsize=13, fontweight="bold", y=1.06)

fig.savefig("intro_demo_m10.pdf",        bbox_inches="tight")
fig.savefig("intro_demo_m10_600dpi.png", bbox_inches="tight", dpi=600)
fig.savefig("intro_demo_m10_300dpi.png", bbox_inches="tight", dpi=300)
plt.close(fig)
print("Saved: intro_demo_m10 (equal-size row, bold labels)")
