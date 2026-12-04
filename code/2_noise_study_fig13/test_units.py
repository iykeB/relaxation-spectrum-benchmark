import numpy as np, pandas as pd
import pinn_noise_core as C
U = '/root/.claude/uploads/03ffc647-a9a3-555b-95dd-d2c089d6f4ad/'
for f, m in [('1252fafa-DMA_m2.xlsx', 2), ('75a711a2-DMA_m3.xlsx', 3)]:
    d = pd.read_excel(U + f).values; w, Gp, Gpp, tau = C.make_dma_data(m)
    print(f"data m={m}: max rel diff w {np.abs(w/d[:,0]-1).max():.1e}  G' {np.abs(Gp/d[:,1]-1).max():.1e}  G'' {np.abs(Gpp/d[:,2]-1).max():.1e}")

lt = np.linspace(-1, 5, 800); dl = np.log(10)*(lt[1]-lt[0])
def spec(centres, widths, amps):
    return sum(a*np.exp(-0.5*((lt-c)/s)**2) for c, s, a in zip(centres, widths, amps))
tk = np.array([4., 16., 64.]); tr = np.log10(tk)
cases = {
 "three clean peaks": spec(tr, [0.03]*3, [10, 6, 3]),
 "two merged (2 and 3)": spec([tr[0], (tr[1]+tr[2])/2], [0.03, 0.25], [10, 6]),
 "three + spurious small bump": spec(list(tr)+[3.6], [0.03]*4, [10, 6, 3, 0.8]),
}
for k, H in cases.items():
    for pr in C.PROMS:
        pos, idx = C.find_peaks_free(lt, H, pr)
    pos, idx = C.find_peaks_free(lt, H, 0.05)
    leg = C.find_peaks_legacy(lt, H, tk)
    print(f"{k:28s} free(5%) n={len(pos)} pos={np.round(pos,3)}  legacy err% = {np.round(np.abs(leg-tr)/tr*100,1)}")
H = cases["three clean peaks"]; _, idx = C.find_peaks_free(lt, H, 0.05)
print("weights of 3 clean peaks (expected 10,6,3 x sqrt(2pi) x 0.03 x ln10):",
      np.round(C.peak_weights(lt, H, idx, dl), 4), np.round(np.array([10,6,3])*np.sqrt(2*np.pi)*0.03*np.log(10), 4))
print("legacy cap check: max reportable pct per peak = 45/k % ->", [round(45/k,1) for k in (1,2,3)])
