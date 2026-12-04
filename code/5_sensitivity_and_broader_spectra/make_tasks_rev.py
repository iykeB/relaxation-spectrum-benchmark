"""Task lists for the revision study.
PINN tasks (one GPU task = 20 trainings):
  Part S on Case 1 data (A0), window grid from the data (no knowledge of the modes):
    P_w800_abs   800 points, published loss                     (baseline on the data window)
    P_w200_abs   200 points, published loss                     (grid as Tikhonov)
    P_w800_rel   800 points, relative residuals                 (residuals as Tikhonov)
    P_w200_rel   200 points, relative residuals                 (grid and residuals as Tikhonov)
    P_w800_abs_l6, P_w800_abs_l4   lambda = 1e-6, 1e-4
  Part C on the fixed window (100 tau points per decade, as in Sec. 5.5):
    PC_base  published settings; PC_l4  lambda = 1e-4 (continuous cases LN1_*, LN2, D_background only)
Tikhonov tasks (CPU; one task = one (variant, case, m, eta) with its repeats):
  Part S on Case 1 data: T_w800_rel (half-decade lambda steps), T_w200_abs (quarter-decade steps)
  Part C: T_C  fixed window grid, 30 points per decade, relative residuals (as Sec. 5.5)
"""
import csv
import numpy as np
import pinn_noise_core as C
import rev_core as R

ETAS = [0.0, 0.01, 0.02, 0.05]
M_S = C.M_VALUES                                  # 0.30 ... 2.00 decades
M_U = C.M_VALUES
REPS = 20

pinn = []
for v in ["P_w800_abs", "P_w200_abs", "P_w800_rel", "P_w200_rel", "P_w800_abs_l6", "P_w800_abs_l4"]:
    for m in M_S:
        for e in ETAS:
            pinn.append(dict(part="S", variant=v, case="A0_original", m=m, eta=e))
for case in R.PART_C:
    ms = [1] if case.startswith("LN1") else (R.M_LN2 if case == "LN2" else M_U)
    for v in (["PC_base", "PC_l4"] if case in ("LN1_w043", "LN1_w150", "LN2", "D_background") else ["PC_base"]):
        if case == "D_background" and v == "PC_base":
            continue                                # already run in the whole-spectrum study
        for m in ms:
            for e in ETAS:
                pinn.append(dict(part="C", variant=v, case=case, m=m, eta=e))

# added after the first analysis: lambda <= 1e-4 left the penalty about 1e-8 of the data loss, so two strong values
# are appended (task indices 476 onward; the first 476 rows are unchanged)
for v in ["P_w800_abs_l0", "P_w800_abs_lp2"]:
    for m in M_S:
        for e in ETAS:
            pinn.append(dict(part="S", variant=v, case="A0_original", m=m, eta=e))
for v in ["PC_l0", "PC_lp2"]:
    for case in ("LN1_w043", "LN1_w150", "LN2", "D_background"):
        ms = [1] if case.startswith("LN1") else (R.M_LN2 if case == "LN2" else M_U)
        for m in ms:
            for e in ETAS:
                pinn.append(dict(part="C", variant=v, case=case, m=m, eta=e))

tik = []
for v in ["T_w800_rel", "T_w200_abs"]:
    for m in M_S:
        for e in ETAS:
            for r0 in ([0] if e == 0 else range(0, REPS, 2 if v == "T_w800_rel" else 10)):
                r1 = 1 if e == 0 else r0 + (2 if v == "T_w800_rel" else 10)
                tik.append(dict(part="S", variant=v, case="A0_original", m=m, eta=e, rep0=r0, rep1=r1))
for case in R.PART_C:
    if case == "D_background":
        continue                                    # already run in the whole-spectrum study
    ms = [1] if case.startswith("LN1") else (R.M_LN2 if case == "LN2" else M_U)
    for m in ms:
        for e in ETAS:
            for r0 in ([0] if e == 0 else range(0, REPS, 10)):
                tik.append(dict(part="C", variant="T_C", case=case, m=m, eta=e, rep0=r0, rep1=1 if e == 0 else r0 + 10))

for name, rows in (("tasks_rev_pinn.csv", pinn), ("tasks_rev_tik.csv", tik)):
    with open(name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(name, len(rows))
