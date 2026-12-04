# ============================================================
# HCC Cell 3 v2 — Error plots, spectrum grid, modulus grids
# Adds separate loss modulus grid (G'')
# Reads all_results.pkl — no retraining needed
# ============================================================

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pickle

# ── Load results ─────────────────────────────────────────────
with open("all_results.pkl", "rb") as f:
    all_results = pickle.load(f)
print(f"Loaded all_results: m values = {sorted(all_results.keys())}")

# ── Journal rcParams ──────────────────────────────────────────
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
    "legend.fontsize"    : 9,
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
    "lines.markersize"   : 5,
    "figure.constrained_layout.use": True,
})

PEAK_COLORS  = ["#0072B2", "#D55E00", "#009E73"]
PEAK_MARKERS = ["o", "s", "^"]
PEAK_LABELS  = [r"$\tau_1 = m$", r"$\tau_2 = m^2$", r"$\tau_3 = m^3$"]
C_DATA = "black"
C_FIT  = "#0072B2"

M_sorted = sorted(all_results.keys())
spacings = np.array([all_results[m]["spacing_dec"] for m in M_sorted])
err_pct  = np.array([all_results[m]["errors_pct"]  for m in M_sorted])
err_abs  = np.array([all_results[m]["errors_abs"]  for m in M_sorted])

# ============================================================
# Figure 1 — Error vs decade spacing
# ============================================================

fig1, axes = plt.subplots(1, 2, figsize=(6.5, 3.0))

ax = axes[0]
for i in range(3):
    ax.plot(spacings, err_pct[:, i],
            color=PEAK_COLORS[i], marker=PEAK_MARKERS[i],
            lw=1.5, ms=5, label=PEAK_LABELS[i])
ax.set_xlabel(r"Decade spacing $\log_{10}(m)$")
ax.set_ylabel("Peak position error (%)")
ax.set_title("(a) Percent error vs. spacing")
ax.legend()
ax.grid(True, which="major", ls="--", lw=0.4, alpha=0.5)
ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(2))
ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(2))

ax = axes[1]
for i in range(3):
    ax.plot(spacings, err_abs[:, i],
            color=PEAK_COLORS[i], marker=PEAK_MARKERS[i],
            lw=1.5, ms=5, label=PEAK_LABELS[i])
ax.set_xlabel(r"Decade spacing $\log_{10}(m)$")
ax.set_ylabel(r"Absolute error $|\Delta\log_{10}(\tau)|$")
ax.set_title(r"(b) Absolute $\log_{10}$ error vs. spacing")
ax.legend()
ax.grid(True, which="major", ls="--", lw=0.4, alpha=0.5)
ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(2))
ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(2))

fig1.savefig("error_vs_spacing.pdf",         bbox_inches="tight")
fig1.savefig("error_vs_spacing_600dpi.png",  bbox_inches="tight", dpi=600)
fig1.savefig("error_vs_spacing_300dpi.png",  bbox_inches="tight", dpi=300)
plt.close(fig1)
print("Saved: error_vs_spacing")

# ============================================================
# Figure 2 — Spectrum grid
# ============================================================

N  = len(M_sorted)
NC = 4
NR = int(np.ceil(N / NC))

fig2, axs = plt.subplots(NR, NC, figsize=(6.5, NR * 1.6))
axs_flat = axs.flatten()

for idx, m in enumerate(M_sorted):
    r      = all_results[m]
    ax     = axs_flat[idx]
    H_norm = r["H"] / r["H"].max()

    ax.plot(r["log10tau"], H_norm, "-", color=C_FIT, lw=1.2)
    for log_t, c in zip(r["peaks_true"], PEAK_COLORS):
        ax.axvline(x=log_t, color=c, ls="--", lw=0.7)

    ax.set_title(f"$m={m}$  ({r['spacing_dec']:.2f} dec)",
                 pad=3, fontsize=9)
    ax.set_xlabel(r"$\log_{10}(\tau)$", fontsize=8)
    ax.set_ylabel(r"$H$ (norm.)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(True, which="major", ls="--", lw=0.3, alpha=0.4)

for idx in range(N, len(axs_flat)):
    axs_flat[idx].set_visible(False)

fig2.suptitle(r"Learned $H(\tau)$ for $\tau = [m,\, m^2,\, m^3]$",
              fontsize=10, y=1.05)
fig2.savefig("spectrum_grid.pdf",         bbox_inches="tight")
fig2.savefig("spectrum_grid_600dpi.png",  bbox_inches="tight", dpi=600)
fig2.savefig("spectrum_grid_300dpi.png",  bbox_inches="tight", dpi=300)
plt.close(fig2)
print("Saved: spectrum_grid")

# ============================================================
# Figure 3 — Storage modulus grid (G')
# ============================================================

NC2 = 3
NR2 = int(np.ceil(N / NC2))

fig3, axs3 = plt.subplots(NR2, NC2, figsize=(6.5, NR2 * 2.0))
axs3_flat = axs3.flatten()

for idx, m in enumerate(M_sorted):
    r  = all_results[m]
    ax = axs3_flat[idx]
    ax.semilogx(r["omega"], r["Gp_data"], ".", color=C_DATA,
                ms=2, label="Data")
    ax.semilogx(r["omega"], r["Gp_pred"], "-", color=C_FIT,
                lw=1.2, label="PINN fit")
    ax.set_title(f"$m={m}$  ({r['spacing_dec']:.2f} dec)",
                 pad=3, fontsize=9)
    ax.set_xlabel(r"$\omega$ (rad s$^{-1}$)", fontsize=8)
    ax.set_ylabel(r"$G'$ (Pa)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7)
    ax.grid(True, which="major", ls="--", lw=0.3, alpha=0.4)
    ax.xaxis.set_minor_locator(ticker.LogLocator(subs="all", numticks=10))

for idx in range(N, len(axs3_flat)):
    axs3_flat[idx].set_visible(False)

fig3.suptitle("Storage modulus $G'$ fit for each $m$",
              fontsize=10, y=1.05)
fig3.savefig("modulus_grid_Gp.pdf",         bbox_inches="tight")
fig3.savefig("modulus_grid_Gp_600dpi.png",  bbox_inches="tight", dpi=600)
fig3.savefig("modulus_grid_Gp_300dpi.png",  bbox_inches="tight", dpi=300)
plt.close(fig3)
print("Saved: modulus_grid_Gp")

# ============================================================
# Figure 4 — Loss modulus grid (G'')  <-- NEW
# ============================================================

fig4, axs4 = plt.subplots(NR2, NC2, figsize=(6.5, NR2 * 2.0))
axs4_flat = axs4.flatten()

for idx, m in enumerate(M_sorted):
    r  = all_results[m]
    ax = axs4_flat[idx]
    ax.semilogx(r["omega"], r["Gpp_data"], ".", color=C_DATA,
                ms=2, label="Data")
    ax.semilogx(r["omega"], r["Gpp_pred"], "-", color="#D55E00",
                lw=1.2, label="PINN fit")
    ax.set_title(f"$m={m}$  ({r['spacing_dec']:.2f} dec)",
                 pad=3, fontsize=9)
    ax.set_xlabel(r"$\omega$ (rad s$^{-1}$)", fontsize=8)
    ax.set_ylabel(r"$G''$ (Pa)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7)
    ax.grid(True, which="major", ls="--", lw=0.3, alpha=0.4)
    ax.xaxis.set_minor_locator(ticker.LogLocator(subs="all", numticks=10))

for idx in range(N, len(axs4_flat)):
    axs4_flat[idx].set_visible(False)

fig4.suptitle("Loss modulus $G''$ fit for each $m$",
              fontsize=10, y=1.05)
fig4.savefig("modulus_grid_Gpp.pdf",         bbox_inches="tight")
fig4.savefig("modulus_grid_Gpp_600dpi.png",  bbox_inches="tight", dpi=600)
fig4.savefig("modulus_grid_Gpp_300dpi.png",  bbox_inches="tight", dpi=300)
plt.close(fig4)
print("Saved: modulus_grid_Gpp")

# ============================================================
# Print summary table
# ============================================================

print("\n" + "="*72)
print(f"{'m':>5}  {'spacing':>9}  {'err tau1(%)':>12}  "
      f"{'err tau2(%)':>12}  {'err tau3(%)':>12}  {'time(s)':>8}")
print("-"*72)
for i, m in enumerate(M_sorted):
    t = all_results[m].get("elapsed_s", 0)
    print(f"{m:>5}  {spacings[i]:>9.4f}  "
          f"{err_pct[i,0]:>12.4f}  {err_pct[i,1]:>12.4f}  "
          f"{err_pct[i,2]:>12.4f}  {t:>8.1f}")
print("="*72)
print("\nAll figures saved. Use scp to download.")
