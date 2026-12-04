"""tasks_pubcfg.csv: control arm with the settings of the PUBLISHED Fig. 8/9/11 run
(Swan job 15878495: 15,000 steps, phase 1 to 4,000, grid extended 2.0 decades).
Anchored grid, as in the paper.  Core (pinn_noise_core.py) is NOT modified."""
import csv
from pinn_noise_core import M_VALUES
ETAS = [0.0, 0.01, 0.02]
rows = [("pubcfg", "anchored", m, e) for e in ETAS for m in M_VALUES]
with open("tasks_pubcfg.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["task_id", "arm", "grid", "m", "eta"])
    for i, r in enumerate(rows): w.writerow([i, *r])
print(f"wrote tasks_pubcfg.csv with {len(rows)} tasks (0-{len(rows)-1})")
