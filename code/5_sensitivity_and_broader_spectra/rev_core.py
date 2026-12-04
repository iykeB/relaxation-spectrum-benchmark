"""
rev_core.py - test spectra, data and scoring for the MTDM revision study (editor comment 4).

Part S (sensitivity, cross-swap) uses the ORIGINAL Case 1 data and noise draws
(pinn_noise_core.make_dma_data, pinn_noise_core.noise_eps) so it is directly comparable with
Sections 5.2 to 5.4 of the paper.

Part C (new spectra) uses the fixed 14 decade window of the whole-spectrum study
(ws_core: centre log10 tau = 2, +/- 7 decades, 40 frequencies per decade):
  LN1_w043  one log-normal peak, width 0.434 decade (sigma = 1 in ln tau, the width used by
            Honerkamp & Weese 1989, Macromolecules 22, p. 4373), total strength 6 MPa
  LN1_w150  one log-normal peak, width 1.5 decades (the Case D background width), 6 MPa
  LN2       two log-normal peaks, width 0.434 decade each, 3 MPa each, separation Delta = log10(m)
  U_mid     three discrete modes, strengths 3 : 0.3 : 3 MPa (weak middle mode)
  U_end     three discrete modes, strengths 3 : 3 : 0.3 MPa (weak end mode)
  D_background  (from ws_core) three discrete modes 3 : 2 : 1 on a broad log-normal background
All Part C spectra have G_e = 1.5 MPa.

Scoring for every spectrum compares the recovered H with the TRUE spectrum's own peaks, found
with the same peak finder (prominence >= 5 % of max H) on the true H evaluated on the same grid
(discrete modes: their positions). Success = same number of peaks as the truth, each true peak
matched within TOL decades. Extra peaks and the relative L2 error of H are recorded as well.
"""
import numpy as np
import pinn_noise_core as C
import ws_core as W

GE = 1.5
CENTRE, HALF_WIN, F_PER_DEC = W.CENTRE, W.HALF_WIN, W.F_PER_DEC
TOL = C.TOL_DEC                     # 0.10 decade
LN_W043 = 1.0 / np.log(10.0)        # 0.434 decade (sigma_ln = 1)
M_LN2 = [7, 10, 15, 20, 30, 50, 100, 316]       # Delta = 0.85 ... 2.50 decades (0.85: truth has ONE maximum)

PART_C = ["LN1_w043", "LN1_w150", "LN2", "U_mid", "U_end", "D_background"]


def fixed_window_w():
    lo, hi = CENTRE - HALF_WIN, CENTRE + HALF_WIN
    n = int(round((hi - lo) * F_PER_DEC)) + 1
    return np.logspace(-hi, -lo, n)               # omega = 1/tau over the window


def lognormal_H(log10tau, centre, sd_dec, total):
    """Log-normal in log10 tau; integral over ln tau equals total."""
    z = (log10tau - centre) / sd_dec
    return total * np.exp(-0.5 * z * z) / (np.sqrt(2 * np.pi) * sd_dec * np.log(10.0))


def continuous_parts(case, m):
    """list of (centre, sd_dec, total) log-normal components, or [] for purely discrete spectra."""
    if case == "LN1_w043":
        return [(CENTRE, LN_W043, 6.0)]
    if case == "LN1_w150":
        return [(CENTRE, 1.5, 6.0)]
    if case == "LN2":
        D = np.log10(m)
        return [(CENTRE - D / 2, LN_W043, 3.0), (CENTRE + D / 2, LN_W043, 3.0)]
    if case == "D_background":
        return [(W.BG["centre"], W.BG["sd_dec"], W.BG["total"])]
    return []


def discrete_parts(case, m):
    """(log10 tau, strengths) of discrete Maxwell modes."""
    D = np.log10(m)
    lt = np.array([CENTRE - D, CENTRE, CENTRE + D])
    if case == "U_mid":
        return lt, np.array([3.0, 0.3, 3.0])
    if case == "U_end":
        return lt, np.array([3.0, 3.0, 0.3])
    if case == "D_background":
        return lt, W.G_MID.copy()
    return np.array([]), np.array([])


def true_H(case, m, log10tau):
    H = np.zeros_like(log10tau, dtype=float)
    for c, s, tot in continuous_parts(case, m):
        H += lognormal_H(log10tau, c, s, tot)
    return H


def make_data(case, m):
    """Clean G'(w), G''(w) for a Part C case on the fixed window."""
    w = fixed_window_w()
    Gp = np.full(len(w), GE); Gpp = np.zeros(len(w))
    lt, g = discrete_parts(case, m)
    if len(lt):
        x = np.outer(w, 10.0 ** lt)
        Gp = Gp + (g * x ** 2 / (1 + x ** 2)).sum(1)
        Gpp = Gpp + (g * x / (1 + x ** 2)).sum(1)
    if continuous_parts(case, m):
        lo, hi = CENTRE - HALF_WIN, CENTRE + HALF_WIN
        ltf = np.linspace(lo - 2, hi + 2, 8001); dl = np.log(10.0) * (ltf[1] - ltf[0])
        Hf = true_H(case, m, ltf); xf = np.outer(w, 10.0 ** ltf)
        Gp = Gp + ((xf ** 2 / (1 + xf ** 2)) * Hf).sum(1) * dl
        Gpp = Gpp + ((xf / (1 + xf ** 2)) * Hf).sum(1) * dl
    return dict(w=w, Gp=Gp, Gpp=Gpp)


def noise_eps(case, m, rep, n):
    """Part C draws: same seed family as the fixed-window whole-spectrum cases (one draw per (m, rep))."""
    rng = np.random.default_rng([20261104, int(m), int(rep)])
    return rng.standard_normal(n), rng.standard_normal(n)


def true_peaks(case, m, log10tau):
    """Positions (log10 tau) of the true spectrum's peaks."""
    lt, g = discrete_parts(case, m)
    if len(lt) and not continuous_parts(case, m):
        return np.sort(lt)
    H = true_H(case, m, log10tau)
    pos = list(C.find_peaks_free(log10tau, H, 0.05)[0])
    if case == "D_background":            # the delta modes sit on top of the background: their positions are the peaks
        pos = list(lt)
    return np.sort(np.array(pos))


def score(case, m, log10tau, H, dln_tau):
    """Success: same number of peaks as the truth, each true peak matched within TOL.
    Also: number of extra peaks, worst position error, relative L2 error (continuous cases)."""
    tp = true_peaks(case, m, log10tau)
    pos = np.asarray(C.find_peaks_free(log10tau, H, 0.05)[0])
    matched = [bool(len(pos)) and np.min(np.abs(pos - t)) <= TOL for t in tp]
    err = [float(np.min(np.abs(pos - t))) if len(pos) else np.nan for t in tp]
    out = dict(n_true=int(len(tp)), n_found=int(len(pos)), n_extra=int(max(0, len(pos) - len(tp))),
               success=bool(len(pos) == len(tp) and all(matched)), all_matched=bool(all(matched)),
               maxerr=float(np.nanmax(err)) if len(pos) else np.nan, peaks=[float(p) for p in pos])
    if continuous_parts(case, m) and case != "D_background":
        Ht = true_H(case, m, log10tau)
        out["rel_L2"] = float(np.sqrt(np.sum((H - Ht) ** 2) / np.sum(Ht ** 2)))
    return out
