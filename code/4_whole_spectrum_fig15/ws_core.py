"""ws_core.py - whole-spectrum test of mode resolution (advisor's question, 2026-11-04).

Question: in the original benchmark the whole spectrum is just the three modes being squeezed,
and the data window moves with them. Do other relaxations far away in the same spectrum change the
lambda that the rules choose, and so the spacing at which the middle modes merge?

Cases (spacing D = log10 m decades between neighbouring middle modes, centred at C = 2):
  A0_original    exactly the original benchmark: tau = m, m^2, m^3; window 2 decades beyond the outer
                 modes; 300 frequencies; 200-point tau grid  (reproduces 07_Tikhonov_Study)
  A1_fixed       three middle modes only, but a FIXED window (C +/- 7 decades) and fixed density
  B1_anchors1    A1 + one fixed mode on each side at C +/- 4 decades (pinned, never moves)
  B2_anchors2    A1 + two fixed modes on each side at C +/- 4 and C +/- 5 decades
  D_background   A1 + a broad, smooth log-normal background spectrum (the "lot of junk" case)
Fixed-window cases use 40 frequencies per decade and a 30-point-per-decade tau grid, so only the
middle spacing changes with m.
"""
import numpy as np
import pinn_noise_core as C

M_VALUES = C.M_VALUES
CENTRE = 2.0
HALF_WIN = 7.0                 # fixed window: log10 tau in [CENTRE-7, CENTRE+7]; omega = 1/tau
F_PER_DEC = 40
TAU_PER_DEC = 30
G_MID = np.array([3.0, 2.0, 1.0])
GE = 1.5
CASES = ["A0_original", "A1_fixed", "B1_anchors1", "B2_anchors2", "D_background"]
BG = dict(total=3.0, centre=CENTRE, sd_dec=1.5)   # background: total strength (Pa), centre, width


def modes(case, m):
    """True discrete modes: (log10 tau, strength, role) ; role 'mid' or 'anchor'."""
    D = np.log10(m)
    if case == "A0_original":
        lt = np.log10([m, m ** 2, m ** 3]); return lt, G_MID.copy(), np.array(["mid"] * 3)
    lt = [CENTRE - D, CENTRE, CENTRE + D]; g = list(G_MID); role = ["mid"] * 3
    if case in ("B1_anchors1", "B2_anchors2"):
        lt += [CENTRE - 4.0, CENTRE + 4.0]; g += [2.0, 2.0]; role += ["anchor"] * 2
    if case == "B2_anchors2":
        lt += [CENTRE - 5.0, CENTRE + 5.0]; g += [1.0, 1.0]; role += ["anchor"] * 2
    o = np.argsort(lt)
    return np.array(lt)[o], np.array(g)[o], np.array(role)[o]


def background_H(log10tau):
    """Log-normal background in log10 tau, normalised so that its integral over ln tau = BG['total']."""
    z = (log10tau - BG["centre"]) / BG["sd_dec"]
    shape = np.exp(-0.5 * z * z)
    norm = np.sqrt(2 * np.pi) * BG["sd_dec"] * np.log(10.0)
    return BG["total"] * shape / norm


def make_data(case, m):
    lt, g, role = modes(case, m)
    if case == "A0_original":
        w, Gp, Gpp, tau = C.make_dma_data(m)
        return dict(w=w, Gp=Gp, Gpp=Gpp, lt=lt, g=g, role=role)
    lo, hi = CENTRE - HALF_WIN, CENTRE + HALF_WIN
    n = int(round((hi - lo) * F_PER_DEC)) + 1
    w = np.logspace(-hi, -lo, n)
    x = np.outer(w, 10.0 ** lt)
    Gp = GE + (g * x ** 2 / (1 + x ** 2)).sum(1)
    Gpp = (g * x / (1 + x ** 2)).sum(1)
    if case == "D_background":
        ltf = np.linspace(lo - 1, hi + 1, 6001); dl = np.log(10.0) * (ltf[1] - ltf[0])
        Hb = background_H(ltf); xf = np.outer(w, 10.0 ** ltf)
        Gp = Gp + ((xf ** 2 / (1 + xf ** 2)) * Hb).sum(1) * dl
        Gpp = Gpp + ((xf / (1 + xf ** 2)) * Hb).sum(1) * dl
    return dict(w=w, Gp=Gp, Gpp=Gpp, lt=lt, g=g, role=role)


def tau_grid(case, w):
    """Tikhonov grid over the measured window, as in ReSpect. A0 keeps the original 200 points."""
    lo, hi = np.log10(1.0 / w.max()), np.log10(1.0 / w.min())
    ns = 200 if case == "A0_original" else int(round((hi - lo) * TAU_PER_DEC)) + 1
    lt = np.linspace(lo, hi, ns)
    return lt, 10.0 ** lt, np.log(10.0) * (lt[1] - lt[0])


def noise_eps(case, m, rep, n):
    if case == "A0_original":
        return C.noise_eps(m, rep)                      # identical draws to the original study
    rng = np.random.default_rng([20261104, int(m), int(rep)])   # same draws for every fixed-window case
    return rng.standard_normal(n), rng.standard_normal(n)


def score(log10tau, H, lt_true, role, m, rel_prom=0.05, tol=C.TOL_DEC):
    """success_all : exactly as many peaks as true modes, each true mode within tol.
       success_mid : the three middle modes each matched within tol, and exactly three peaks in the
                     middle region (|x - centre| <= D + 0.75 decades); anchors not required.
       anchors_ok  : every anchor matched within tol (True if there are none)."""
    pos, idx = C.find_peaks_free(log10tau, H, rel_prom)
    pos = np.asarray(pos)
    def matched(t): return bool(len(pos)) and np.min(np.abs(pos - t)) <= tol
    mid = lt_true[role == "mid"]; anc = lt_true[role == "anchor"]
    c = np.median(mid); D = np.log10(m)
    in_mid = pos[np.abs(pos - c) <= D + 0.75] if len(pos) else pos
    s_mid = len(in_mid) == 3 and all(matched(t) for t in mid)
    a_ok = all(matched(t) for t in anc)
    s_all = len(pos) == len(lt_true) and all(matched(t) for t in lt_true)
    err_mid = [float(np.min(np.abs(pos - t))) if len(pos) else np.nan for t in mid]
    return dict(n_found=int(len(pos)), success_all=bool(s_all), success_mid=bool(s_mid), anchors_ok=bool(a_ok),
                maxerr_mid=float(np.nanmax(err_mid)) if len(pos) else np.nan, peaks=[float(p) for p in pos])


def respect_index(path, factor=1.05):
    """ReSpect (Takeh & Shanbhag 2013): lambda_C with rho = 1.05 rho(lambda_min); path is large -> small lambda."""
    rmin = path[-1]["rms_rel"]
    return [i for i, p in enumerate(path) if p["rms_rel"] <= factor * rmin][0]
