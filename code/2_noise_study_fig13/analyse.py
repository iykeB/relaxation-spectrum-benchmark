"""Gathers results/task_*.json and writes tables, figures and key numbers to analysis/.
Runs on the login node in seconds (numpy + matplotlib only)."""
import glob, json, os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

OUT = "analysis"; os.makedirs(OUT, exist_ok=True)
TIERS = [0.99, 0.95, 0.90, 0.80, 0.50]
NBOOT = 2000
rng = np.random.default_rng(0)

# ------------------------------------------------------------- load
tasks = [json.load(open(f)) for f in sorted(glob.glob("results/task_*.json"))]
print(f"loaded {len(tasks)} task files")
D = {}                       # (arm, m, eta) -> list of run dicts (index = rep)
for t in tasks:
    mt = t["meta"]; D[(mt["arm"], mt["m"], mt["eta"])] = sorted(t["runs"], key=lambda r: r["rep"])
M = sorted({k[1] for k in D}); ETAS = sorted({k[2] for k in D if k[0] == "noise"})
SP = {m: np.log10(m) for m in M}
R = max(len(v) for v in D.values())

def arr(arm, m, eta, key, sub=None):
    runs = D.get((arm, m, eta), [])
    v = [r[key] if sub is None else r[key][sub] for r in runs]
    return np.array(v, dtype=float)

def resolved(arm, m, eta, prom="p05", tol=0.10):
    runs = D.get((arm, m, eta), [])
    return np.array([(r[f"n_found_{prom}"] == 3) and (np.nanmax(r[f"err_{prom}"]) <= tol) for r in runs], float)

def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n)) / d; h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return (c - h, c + h)

# ------------------------------------------------------------- long table
with open(f"{OUT}/runs_long.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["arm", "m", "spacing_dec", "eta_pct", "rep", "n_found_p02", "n_found_p05", "n_found_p10",
                "err1", "err2", "err3", "maxerr", "resolved", "w1", "w2", "w3", "Ge",
                "legacy_pct1", "legacy_pct2", "legacy_pct3", "rmse_clean_Gp", "rmse_clean_Gpp"])
    for (arm, m, eta), runs in sorted(D.items()):
        for r in runs:
            e = r["err_p05"]; wt = r.get("weights", [np.nan]*3)
            w.writerow([arm, m, f"{SP[m]:.4f}", eta*100, r["rep"], r["n_found_p02"], r["n_found_p05"], r["n_found_p10"],
                        *e, r["maxerr_p05"], int(r["resolved_p05"]), *wt, r["Ge"], *r["legacy_err_pct"],
                        r["rmse_vs_clean_Gp"], r["rmse_vs_clean_Gpp"]])

# ------------------------------------------------------------- summary per cell
S = {}; rows = []
for (arm, m, eta) in sorted(D):
    res = resolved(arm, m, eta); n = len(res); k = int(res.sum())
    me = arr(arm, m, eta, "maxerr_p05"); nf = arr(arm, m, eta, "n_found_p05")
    lo, hi = wilson(k, n); S[(arm, m, eta)] = k / n
    q = np.nanpercentile(me, [25, 50, 75]) if np.isfinite(me).any() else [np.nan]*3
    rows.append([arm, m, round(SP[m], 3), eta*100, n, k, round(k/n, 3), round(lo, 3), round(hi, 3),
                 int((nf < 3).sum()), int((nf > 3).sum()), *[round(x, 4) for x in q],
                 round(float(np.median(arr(arm, m, eta, "Ge"))), 4)])
with open(f"{OUT}/summary_cells.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["arm", "m", "spacing_dec", "eta_pct", "n", "n_resolved", "success", "wilson_lo", "wilson_hi",
                "n_fewer_than_3", "n_more_than_3", "maxerr_q25", "maxerr_median", "maxerr_q75", "Ge_median"])
    w.writerows(rows)

# ------------------------------------------------------------- resolution boundary per noise level
def boundary(succ_by_m, level):
    """smallest tested spacing s such that success >= level at s and every larger spacing"""
    ok = [m for m in M if all(succ_by_m[mm] >= level for mm in M if mm >= m)]
    if not ok: return None
    return min(ok)

bound = {}
sens = {}
for eta in ETAS:
    for lev in (0.9, 0.5):
        b = boundary({m: S[("noise", m, eta)] for m in M}, lev)
        bound[(eta, lev)] = b
    for prom in ("p02", "p05", "p10"):
        for tol in (0.05, 0.10, 0.20):
            sb = {m: resolved("noise", m, eta, prom, tol).mean() for m in M}
            sens[(eta, prom, tol)] = boundary(sb, 0.9)

def mstr(b):
    if b is None: return "none"
    i = M.index(b)
    return f"{SP[b]:.2f} dec (m={b})" + ("" if i == 0 else f", between {SP[M[i-1]]:.2f} and {SP[b]:.2f}")

with open(f"{OUT}/boundary.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["eta_pct", "boundary90_m", "boundary90_dec", "boundary50_m", "boundary50_dec",
                                   "sens_min_dec_over_prom_tol", "sens_max_dec_over_prom_tol"])
    for eta in ETAS:
        b9, b5 = bound[(eta, 0.9)], bound[(eta, 0.5)]
        sv = [SP[v] for (e, p, t), v in sens.items() if e == eta and v is not None]
        w.writerow([eta*100, b9, round(SP[b9], 3) if b9 else "", b5, round(SP[b5], 3) if b5 else "",
                    round(min(sv), 3) if sv else "", round(max(sv), 3) if sv else ""])

# ------------------------------------------------------------- noise limits per m (retention tiers)
def crossing(ratio, q):
    """first noise level where ratio < q; interpolate in log(eta); first interval linear (flagged)."""
    for j in range(1, len(ETAS)):
        if ratio[j] < q:
            r0, r1 = ratio[j-1], ratio[j]; f = (r0 - q) / (r0 - r1) if r0 != r1 else 0.0
            if j == 1:
                return ETAS[1] * f, "first-interval"
            return 10 ** (np.log10(ETAS[j-1]) + f * (np.log10(ETAS[j]) - np.log10(ETAS[j-1]))), ""
    return np.inf, "not crossed"

lim_rows = []; LIM = {}
for m in M:
    mat = np.array([resolved("noise", m, eta) for eta in ETAS])     # (n_eta, R), paired by rep
    s0 = mat[0].mean()
    if s0 == 0:
        for q in TIERS: lim_rows.append([m, round(SP[m], 3), s0, q, "", "", "clean success is 0"])
        continue
    for q in TIERS:
        est, flag = crossing(mat.mean(1) / s0, q)
        bs = []
        for _ in range(NBOOT):
            idx = rng.integers(0, mat.shape[1], mat.shape[1]); mb = mat[:, idx]
            if mb[0].mean() == 0: continue
            e, _f = crossing(mb.mean(1) / mb[0].mean(), q)
            if np.isfinite(e): bs.append(np.log10(e))
        se = float(np.std(bs)) if len(bs) > 10 else np.nan
        LIM[(m, q)] = (est, flag)
        lim_rows.append([m, round(SP[m], 3), round(s0, 3), q, "" if not np.isfinite(est) else round(est*100, 3),
                         "" if not np.isfinite(se) else round(se, 3), flag])
with open(f"{OUT}/noise_limits.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["m", "spacing_dec", "clean_success", "tier", "eta_limit_pct", "bootstrap_se_log10", "flag"])
    w.writerows(lim_rows)

# ------------------------------------------------------------- Fig. 11 reproducibility at zero noise
rep_rows = []
for m in M:
    for k in range(3):
        v = arr("noise", m, 0.0, "legacy_err_pct", k)
        rep_rows.append([m, round(SP[m], 3), k+1, round(np.median(v), 3), round(v.min(), 3), round(v.max(), 3)])
with open(f"{OUT}/fig11_reproducibility.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["m", "spacing_dec", "peak", "legacy_pct_median", "min", "max"]); w.writerows(rep_rows)

# ------------------------------------------------------------- figures
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 9, "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in",
                     "figure.dpi": 150, "savefig.bbox": "tight"})
INK, MUTED = "#14213D", "#6B7684"
PEAKC = ["#0072B2", "#D55E00", "#009E73"]
seq = plt.get_cmap("Blues")
def save(fig, name):
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})): fig.savefig(f"{OUT}/{name}.{ext}", **kw)
    plt.close(fig)
etalab = ["0" if e == 0 else (f"{e*100:g}") for e in ETAS]

# F1 resolution map
grid = np.array([[S[("noise", m, e)] for m in M] for e in ETAS])
fig, ax = plt.subplots(figsize=(6.5, 3.4))
cmap = LinearSegmentedColormap.from_list("t", ["#F4F7FA", "#9CC9C8", "#0E7C7B", "#0A4F4E"])
im = ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="auto", origin="lower")
for i in range(len(ETAS)):
    for j in range(len(M)):
        v = grid[i, j]; ax.text(j, i, f"{v*100:.0f}", ha="center", va="center", fontsize=7,
                                color="white" if v > 0.55 else INK)
xb = []
for i, e in enumerate(ETAS):
    b = bound[(e, 0.9)]; xb.append(M.index(b) - 0.5 if b is not None else len(M) - 0.5)
ax.step(xb + [xb[-1]], list(np.arange(len(ETAS)) - 0.5) + [len(ETAS) - 0.5], where="post", color=INK, lw=1.6)
ax.set_xticks(range(len(M))); ax.set_xticklabels([f"{SP[m]:.2f}" for m in M], rotation=0, fontsize=7)
ax.set_yticks(range(len(ETAS))); ax.set_yticklabels(etalab)
ax.set_xlabel(r"Mode spacing (decades), $\log_{10} m$"); ax.set_ylabel("Relative noise on $G'$, $G''$ (%)")
cb = fig.colorbar(im, ax=ax, pad=0.02); cb.set_label(f"Runs resolving all three modes (%, n={R})")
cb.set_ticks([0, .25, .5, .75, 1]); cb.set_ticklabels(["0", "25", "50", "75", "100"])
save(fig, "fig_resolution_map")

# F2 error vs spacing per noise level (Fig. 11 analogue, decades)
fig, ax = plt.subplots(figsize=(5.0, 3.2))
cols = [seq(0.35 + 0.6 * i / max(1, len(ETAS) - 1)) for i in range(len(ETAS))]
for i, e in enumerate(ETAS):
    med = [np.nanmedian(arr("noise", m, e, "maxerr_p05")) if np.isfinite(arr("noise", m, e, "maxerr_p05")).any() else np.nan for m in M]
    ax.plot([SP[m] for m in M], med, "-o", ms=3, lw=1.3, color=cols[i], label=f"{etalab[i]} %")
ax.axhline(0.10, color=MUTED, ls="--", lw=0.8); ax.text(1.98, 0.105, "tolerance 0.1 dec", ha="right", va="bottom", fontsize=7, color=MUTED)
ax.set_yscale("log"); ax.set_xlabel(r"Mode spacing (decades), $\log_{10} m$")
ax.set_ylabel(r"Median worst peak error $|\Delta \log_{10}\tau|$ (dec)")
ax.legend(title="noise", fontsize=7, title_fontsize=7, ncol=2, frameon=False)
save(fig, "fig_error_vs_spacing_noise")

# F3 example spectra (rep 0) for spacings near the boundary
show_m = [m for m in (3, 4, 5, 7) if m in M]; show_e = [e for e in (0.0, 0.01, 0.02, 0.05) if e in ETAS]
fig, axs = plt.subplots(len(show_e), len(show_m), figsize=(6.5, 1.25 * len(show_e) + 0.4), sharey=True, squeeze=False)
for i, e in enumerate(show_e):
    for j, m in enumerate(show_m):
        ax = axs[i, j]; t = [x for x in tasks if x["meta"]["arm"] == "noise" and x["meta"]["m"] == m and x["meta"]["eta"] == e]
        if not t: ax.axis("off"); continue
        z = np.load(f"results/task_{t[0]['meta']['task']:03d}.npz"); H = z["H"][0]; lt = z["log10tau"]
        ax.plot(lt, H / H.max(), color=INK, lw=1.0)
        for k, tt in enumerate(np.log10(t[0]["meta"]["tau"])): ax.axvline(tt, color=PEAKC[k], ls="--", lw=0.7)
        ax.set_yticks([]); ax.tick_params(labelsize=7)
        if i == 0: ax.set_title(f"{SP[m]:.2f} dec (m={m})", fontsize=8)
        if j == 0: ax.set_ylabel(f"{e*100:g} %", fontsize=8)
        if i == len(show_e) - 1: ax.set_xlabel(r"$\log_{10}\tau$", fontsize=8)
save(fig, "fig_example_spectra")

# F4 retention curves
fig, ax = plt.subplots(figsize=(5.0, 3.0))
mm_ = [m for m in M if S[("noise", m, 0.0)] > 0]
cm = [seq(0.45 + 0.5 * i / max(1, len(mm_) - 1)) for i in range(len(mm_))]
floor = ETAS[1] / 2
xs = [floor] + ETAS[1:]
for i, m in enumerate(mm_):
    s0 = S[("noise", m, 0.0)]; ax.plot(xs, [S[("noise", m, e)] / s0 * 100 for e in ETAS], "-o", ms=3, lw=1.2, color=cm[i], label=f"{SP[m]:.2f}")
for q in (0.9, 0.5): ax.axhline(q*100, color=MUTED, ls=":", lw=0.8)
ax.set_xscale("log"); ax.set_xticks(xs); ax.set_xticklabels(["0"] + [f"{e*100:g}" for e in ETAS[1:]])
ax.set_xlabel(f"Relative noise (%)  [0 drawn at {floor*100:g} %]"); ax.set_ylabel("Success kept (% of clean)")
ax.legend(title="spacing (dec)", fontsize=6.5, title_fontsize=7, ncol=2, frameon=False, loc="lower left")
save(fig, "fig_retention")

# F5 Fig. 11 reproducibility (legacy metric, zero noise, spread over initialisations)
fig, ax = plt.subplots(figsize=(5.0, 3.0))
for k in range(3):
    xs_ = np.array([SP[m] for m in M]) + (k - 1) * 0.012
    v = [arr("noise", m, 0.0, "legacy_err_pct", k) for m in M]
    med = np.array([np.median(x) for x in v]); lo = np.array([x.min() for x in v]); hi = np.array([x.max() for x in v])
    ax.errorbar(xs_, med, yerr=[med - lo, hi - med], fmt="o-", ms=3, lw=1, capsize=2, color=PEAKC[k], label=[r"$\tau_1$", r"$\tau_2$", r"$\tau_3$"][k])
ax.set_xlabel(r"Mode spacing (decades), $\log_{10} m$"); ax.set_ylabel("Peak error, original metric (%)")
ax.set_title(f"Zero noise: median and range over {R} initialisations", fontsize=8)
ax.legend(frameon=False, fontsize=7)
save(fig, "fig_fig11_reproducibility")

# F6 grid control
if any(k[0] == "gridctl" for k in D):
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    for e, ls in ((0.0, "-"), (0.01, "--")):
        ax.plot([SP[m] for m in M], [S.get(("noise", m, e), np.nan)*100 for m in M], ls, marker="o", ms=3, color="#0E7C7B", label=f"anchored grid, {e*100:g} %")
        ax.plot([SP[m] for m in M], [S.get(("gridctl", m, e), np.nan)*100 for m in M], ls, marker="s", ms=3, color="#C8452D", label=f"window grid, {e*100:g} %")
    ax.set_xlabel(r"Mode spacing (decades), $\log_{10} m$"); ax.set_ylabel("Runs resolving all three modes (%)")
    ax.legend(frameon=False, fontsize=7)
    save(fig, "fig_grid_control")

# ------------------------------------------------------------- key numbers
key = {"n_tasks": len(tasks), "reps": R, "etas_pct": [e*100 for e in ETAS], "spacings": {str(m): SP[m] for m in M},
       "success": {f"{a}|{m}|{e*100:g}": S[(a, m, e)] for (a, m, e) in S},
       "boundary90": {f"{e*100:g}": (SP[bound[(e, 0.9)]] if bound[(e, 0.9)] else None) for e in ETAS},
       "boundary50": {f"{e*100:g}": (SP[bound[(e, 0.5)]] if bound[(e, 0.5)] else None) for e in ETAS},
       "limits_pct": {f"{m}|{q}": (None if not np.isfinite(v[0]) else v[0]*100, v[1]) for (m, q), v in LIM.items()},
       "elapsed_min": {str(t["meta"]["task"]): t["meta"]["elapsed_s"]/60 for t in tasks},
       "core_md5": sorted({t["meta"]["core_md5"] for t in tasks}), "jobs": sorted({t["meta"]["job"] for t in tasks})}
json.dump(key, open(f"{OUT}/key_numbers.json", "w"), indent=1, default=float)

print("\nResolution boundary (>=90% of runs resolve, all larger spacings too):")
for e in ETAS: print(f"  noise {e*100:>5g} %  ->  {mstr(bound[(e, 0.9)])}")
print("\nNoise limits for the spacings at/above the clean boundary (success kept >= tier x clean):")
for m in M:
    if (m, 0.9) in LIM:
        print(f"  {SP[m]:.2f} dec: " + "  ".join(f"{int(q*100)}%: " + ("> 10" if not np.isfinite(LIM[(m, q)][0]) else f"{LIM[(m, q)][0]*100:.3g}" + ("*" if LIM[(m, q)][1] == "first-interval" else "")) + "%" for q in TIERS))
print(f"\nwrote tables and figures to {OUT}/")
