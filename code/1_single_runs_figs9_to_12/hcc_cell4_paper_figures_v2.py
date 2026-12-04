# ============================================================
# HCC Cell 4 v2 — Paper-specific figures (corrected layout)
#   Figure A: Introduction demo — single m=10 case (SM, LM, RS in a row)
#   Figure B: Section 4 — Storage modulus grid, m=2,3,4,5 (2x2)
#   Figure C: Section 4 — Loss modulus grid,    m=2,3,4,5 (2x2)
#   Figure D: Section 4 — Relaxation spectrum grid, m=2,3,4,5 (2x2)
#   (Error plot untouched — use existing error_vs_spacing.pdf)
#
# Reads all_results.pkl — no retraining needed
# ============================================================

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.gridspec as gridspec
import pickle

with open("all_results.pkl", "rb") as f:
    all_results = pickle.load(f)
print(f"Loaded all_results: m values = {sorted(all_results.keys())}")

plt.rcParams.update({
    "figure.dpi"         : 150,
    "font.family"        : "serif",
    "font.serif"         : ["DejaVu Serif"],
    "mathtext.fontset"   : "stix",
    "font.size"          : 10,
    "axes.titlesize"     : 10,
    "axes.labelsize"     : 10,
    "xtick.labelsize"    : 9,
    "ytick.labelsize"    : 9,
    "legend.fontsize"    : 8,
    "legend.framealpha"  : 0.9,
    "legend.edgecolor"   : "0.7",
    "axes.linewidth"     : 0.8,
    "xtick.major.width"  : 0.8,
    "ytick.major.width"  : 0.8,
    "xtick.minor.width"  : 0.5,
    "ytick.minor.width"  : 0.5,
    "xtick.direction"    : "in",
    "ytick.direction"    : "in",
    "xtick.top"          : True,
    "ytick.right"        : True,
    "lines.linewidth"    : 1.5,
    "lines.markersize"   : 4,
})

C_DATA    = "black"
C_FIT_GP  = "#0072B2"
C_FIT_GPP = "#D55E00"
C_SPEC    = "#0072B2"
PEAK_COLORS = ["#0072B2", "#D55E00", "#009E73"]

M_2X2 = [2, 3, 4, 5]   # top-left, top-right, bottom-left, bottom-right


def make_2x2(field, savename, ylabel, title_prefix, kind):
    """
    kind: 'modulus_Gp', 'modulus_Gpp', or 'spectrum'
    Builds a 2x2 grid: m=2 (top-left), m=3 (top-right),
                        m=4 (bottom-left), m=5 (bottom-right)
    """
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.6), constrained_layout=True)
    axs_flat = axs.flatten()

    for idx, m in enumerate(M_2X2):
        r  = all_results[m]
        ax = axs_flat[idx]

        if kind == "modulus_Gp":
            ax.semilogx(r["omega"], r["Gp_data"], ".", color=C_DATA,
                        ms=2.5, label="Data")
            ax.semilogx(r["omega"], r["Gp_pred"], "-", color=C_FIT_GP,
                        lw=1.3, label="PINN fit")
            ax.set_xlabel(r"$\omega$ (rad s$^{-1}$)")
            ax.set_ylabel(r"$G'$ (Pa)")
            ax.xaxis.set_minor_locator(ticker.LogLocator(subs="all", numticks=10))

        elif kind == "modulus_Gpp":
            ax.semilogx(r["omega"], r["Gpp_data"], ".", color=C_DATA,
                        ms=2.5, label="Data")
            ax.semilogx(r["omega"], r["Gpp_pred"], "-", color=C_FIT_GPP,
                        lw=1.3, label="PINN fit")
            ax.set_xlabel(r"$\omega$ (rad s$^{-1}$)")
            ax.set_ylabel(r"$G''$ (Pa)")
            ax.xaxis.set_minor_locator(ticker.LogLocator(subs="all", numticks=10))

        elif kind == "spectrum":
            H_norm = r["H"] / r["H"].max()
            ax.plot(r["log10tau"], H_norm, "-", color=C_SPEC,
                    lw=1.3, label=r"Learned $H(\tau)$")
            for log_t, c in zip(r["peaks_true"], PEAK_COLORS):
                ax.axvline(x=log_t, color=c, ls="--", lw=0.8)
            ax.set_xlabel(r"$\log_{10}(\tau)$")
            ax.set_ylabel(r"$H$ (norm.)")

        ax.set_title(f"$m={m}$  ({r['spacing_dec']:.2f} dec)", fontsize=9)
        ax.legend(fontsize=7, loc="best")
        ax.grid(True, which="major", ls="--", lw=0.3, alpha=0.4)

    fig.suptitle(title_prefix, fontsize=10, y=1.04)
    fig.savefig(f"{savename}.pdf",        bbox_inches="tight")
    fig.savefig(f"{savename}_600dpi.png", bbox_inches="tight", dpi=600)
    fig.savefig(f"{savename}_300dpi.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved: {savename}")


# ============================================================
# FIGURE A — Introduction demo: m=10 only (1 row, 3 panels)
# ============================================================

m_intro = 10
r = all_results[m_intro]

figA = plt.figure(figsize=(9.5, 2.8), constrained_layout=True)
gsA  = gridspec.GridSpec(1, 3, figure=figA)

ax_sm = figA.add_subplot(gsA[0, 0])
ax_sm.semilogx(r["omega"], r["Gp_data"], ".", color=C_DATA, ms=2.5, label="Data")
ax_sm.semilogx(r["omega"], r["Gp_pred"], "-", color=C_FIT_GP, lw=1.3, label="PINN fit")
ax_sm.set_xlabel(r"$\omega$ (rad s$^{-1}$)")
ax_sm.set_ylabel(r"$G'$ (Pa)")
ax_sm.set_title("Storage modulus", fontsize=9)
ax_sm.legend(fontsize=7)
ax_sm.grid(True, which="major", ls="--", lw=0.3, alpha=0.4)
ax_sm.xaxis.set_minor_locator(ticker.LogLocator(subs="all", numticks=10))

ax_lm = figA.add_subplot(gsA[0, 1])
ax_lm.semilogx(r["omega"], r["Gpp_data"], ".", color=C_DATA, ms=2.5, label="Data")
ax_lm.semilogx(r["omega"], r["Gpp_pred"], "-", color=C_FIT_GPP, lw=1.3, label="PINN fit")
ax_lm.set_xlabel(r"$\omega$ (rad s$^{-1}$)")
ax_lm.set_ylabel(r"$G''$ (Pa)")
ax_lm.set_title("Loss modulus", fontsize=9)
ax_lm.legend(fontsize=7)
ax_lm.grid(True, which="major", ls="--", lw=0.3, alpha=0.4)
ax_lm.xaxis.set_minor_locator(ticker.LogLocator(subs="all", numticks=10))

ax_rs = figA.add_subplot(gsA[0, 2])
H_norm = r["H"] / r["H"].max()
ax_rs.plot(r["log10tau"], H_norm, "-", color=C_SPEC, lw=1.3, label=r"$H(\tau)$")
for log_t, c in zip(r["peaks_true"], PEAK_COLORS):
    ax_rs.axvline(x=log_t, color=c, ls="--", lw=0.8)
ax_rs.set_xlabel(r"$\log_{10}(\tau)$")
ax_rs.set_ylabel(r"$H$ (norm.)")
ax_rs.set_title("Relaxation spectrum", fontsize=9)
ax_rs.grid(True, which="major", ls="--", lw=0.3, alpha=0.4)

figA.suptitle(f"$m={m_intro}$  (1.00 decade spacing)", fontsize=10, y=1.05)
figA.savefig("intro_demo_m10.pdf",        bbox_inches="tight")
figA.savefig("intro_demo_m10_600dpi.png", bbox_inches="tight", dpi=600)
figA.savefig("intro_demo_m10_300dpi.png", bbox_inches="tight", dpi=300)
plt.close(figA)
print("Saved: intro_demo_m10")

# ============================================================
# FIGURE B, C, D — three separate 2x2 grids for m=2,3,4,5
# ============================================================

make_2x2("Gp",  "section4_storage_modulus_m2345",
          r"$G'$ (Pa)", "Storage modulus, $m=2$\u20135", "modulus_Gp")

make_2x2("Gpp", "section4_loss_modulus_m2345",
          r"$G''$ (Pa)", "Loss modulus, $m=2$\u20135", "modulus_Gpp")

make_2x2("H",   "section4_spectrum_m2345",
          r"$H$ (norm.)", "Relaxation spectrum, $m=2$\u20135", "spectrum")

print("\nNote: error_vs_spacing.pdf untouched — covers m=2 to 100 as before.")
print("All paper figures saved. Use scp to download.")
