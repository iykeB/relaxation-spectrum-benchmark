"""Fig. 17 (V10, Sec. 5.6): example recoveries of broader spectra at 1 % noise (repeat 0 of each method).
Truth in black; PINN (lambda 1e-8, and 1e-4 where run), Tikhonov with the ReSpect and L-curve rules.
  cd 09_Revision_Study && ../.venv/bin/python figs/make_fig17_broader.py figs/out"""
import sys, os, json, glob, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "."); import rev_core as R, ws_core as W
out = sys.argv[1]; os.makedirs(out, exist_ok=True); ETA = 0.01
INK, TEAL, PINK, BLUE, CORAL, MUTED = "#14213D", "#0E7C7B", "#B0457A", "#1F5BC4", "#C8452D", "#6B7684"
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif", "font.size": 9,
                     "xtick.direction": "in", "ytick.direction": "in", "axes.edgecolor": INK})
def find(root, variant, case, m, eta):
    for f in glob.glob(f"{root}/{variant}/{case}/task_*.json") if variant else glob.glob(f"{root}/{case}/task_*.json"):
        J = json.load(open(f)); mt = J["meta"]
        if mt["m"] == m and abs(mt["eta"] - eta) < 1e-9 and (not isinstance(mt.get("reps"), list) or mt["reps"][0] == 0):
            return np.load(f.replace(".json", ".npz")), J
    return None, None
PANELS = [("LN1_w043", 1, "(a) one log-normal peak, width 0.43 dec"), ("LN1_w150", 1, "(b) one log-normal peak, width 1.5 dec"),
          ("LN2", 10, "(c) two log-normal peaks, 1.00 dec apart"), ("U_mid", 10, "(d) 3 : 0.3 : 3 MPa, 1.00 dec apart"),
          ("U_end", 5, "(e) 3 : 3 : 0.3 MPa, 0.70 dec apart"), ("D_background", 10, "(f) Case D: modes on a background, 1.00 dec")]
fig, axs = plt.subplots(2, 3, figsize=(11.0, 6.0), gridspec_kw=dict(hspace=0.38, wspace=0.22))
for ax, (case, m, title) in zip(axs.flat, PANELS):
    lt_f = np.linspace(-5, 9, 2801)
    Ht = R.true_H(case, m, lt_f); ax.plot(lt_f, Ht, color=INK, lw=1.2, label="truth (continuous part)" if Ht.max() > 0 else None)
    ltd, gd = R.discrete_parts(case, m)
    for i, x in enumerate(ltd): ax.axvline(x, color=INK, ls=(0, (2, 2)), lw=0.8, label="true discrete modes" if i == 0 else None)
    if case == "D_background":
        zP, _ = find("../08_WholeSpectrum_Study/results_pinn", None, case, m, ETA); zT, _ = find("../08_WholeSpectrum_Study/results", None, case, m, ETA)
        zP4, _ = find("results_pinn", "PC_lp2", case, m, ETA)
    else:
        zP, _ = find("results_pinn", "PC_base", case, m, ETA); zP4, _ = find("results_pinn", "PC_lp2", case, m, ETA); zT, _ = find("results_tik", "T_C", case, m, ETA)
    if zT is not None:
        ax.plot(zT["log10tau"], zT["H_lcurve"][0], color=CORAL, lw=1.0, label="Tikhonov, L-curve")
        ax.plot(zT["log10tau"], zT["H_respect"][0], color=BLUE, lw=1.3, label="Tikhonov, ReSpect")
    if zP is not None: ax.plot(zP["log10tau"], zP["H"][0], color=TEAL, lw=1.3, label="PINN, $\\lambda$ = 1e-8")
    if zP4 is not None: ax.plot(zP4["log10tau"], zP4["H"][0], color=PINK, lw=1.3, ls="--", label="PINN, $\\lambda$ = 100")
    c = R.CENTRE; ax.set_xlim(c - 4, c + 4); ax.set_title(title, fontsize=9)
    ymax = max([Ht.max()] + [z[k][0].max() if k != "H" else z["H"][0].max() for z, k in ((zT, "H_respect"), (zP, "H"), (zP4, "H")) if z is not None])
    ax.set_ylim(0, 1.15 * ymax)
    ax.set_xlabel(r"$\log_{10}\tau$ (s)")
axs[0, 0].set_ylabel(r"$H(\tau)$ (MPa)"); axs[1, 0].set_ylabel(r"$H(\tau)$ (MPa)")
h, l = [], []
for a in axs.flat:
    for hh, ll in zip(*a.get_legend_handles_labels()):
        if ll not in l: h.append(hh); l.append(ll)
fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.07))
fig.savefig(f"{out}/Fig17.pdf", bbox_inches="tight"); fig.savefig(f"{out}/Fig17.png", dpi=300, bbox_inches="tight"); print("ok")
