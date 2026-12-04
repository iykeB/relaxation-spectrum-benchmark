"""Compare the published-settings control (15k steps, phase 1 to 4k, grid +2.0 dec)
with the main noise study (30k steps, phase 1 to 8k, grid +1.5 dec), same seeds and noise draws.
Written 2026-10-09 (Claude, Cowork session). Reads raw per-run JSON only."""
import json, glob, sys, numpy as np, collections
main_dir, pub_dir = sys.argv[1], sys.argv[2]
def load(d, arm):
    out = {}
    for f in sorted(glob.glob(d + "/task_*.json")):
        J = json.load(open(f)); m = J["meta"]
        if m["arm"] != arm: continue
        out[(m["m"], round(m["eta"] * 100, 2))] = J
    return out
A = load(main_dir, "noise"); B = load(pub_dir, "pubcfg")
print(f"{'m':>4} {'dec':>5} {'eta%':>5} | {'main ok':>7} {'few':>3} {'many':>4} {'med maxerr':>10} | {'pub ok':>6} {'few':>3} {'many':>4} {'med maxerr':>10} | legacy tau2 % pub median[min,max]")
for key in sorted(B):
    m, e = key; ra, rb = A[key]["runs"], B[key]["runs"]
    def s(runs):
        ok = sum(r["resolved_p05"] for r in runs); few = sum(r["n_found_p05"] < 3 for r in runs)
        many = sum(r["n_found_p05"] > 3 for r in runs)
        me = [r["maxerr_p05"] for r in runs if r["n_found_p05"] == 3]
        return ok, few, many, (np.median(me) if me else float("nan"))
    sa, sb = s(ra), s(rb)
    l2 = [r["legacy_err_pct"][1] for r in rb]
    print(f"{m:>4} {np.log10(m):5.2f} {e:5g} | {sa[0]:>4}/20 {sa[1]:>3} {sa[2]:>4} {sa[3]:10.3f} | {sb[0]:>3}/20 {sb[1]:>3} {sb[2]:>4} {sb[3]:10.3f} | {np.median(l2):6.2f} [{min(l2):.2f}, {max(l2):.2f}]")
# legacy metric max over the three peaks at eta=0 for m>=4, both configs
for name, D in (("main 30k", A), ("pub 15k", B)):
    worst = [max(r["legacy_err_pct"]) for (m, e), J in D.items() if e == 0 and m >= 4 for r in J["runs"]]
    frac = np.mean(np.array(worst) < 1.5)
    print(f"{name}: eta=0, m>=4: runs with all three legacy errors < 1.5 %: {frac*100:.0f} % of {len(worst)}")
