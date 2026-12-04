"""tasks_tik.csv: one task per (m, eta). Same 11 spacings x 8 noise levels as the PINN noise study."""
import csv
from pinn_noise_core import M_VALUES
ETAS = [0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10]
rows = [(m, e) for m in M_VALUES for e in ETAS]
with open("tasks_tik.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["task_id", "m", "eta"])
    for i, r in enumerate(rows): w.writerow([i, *r])
print(f"wrote tasks_tik.csv with {len(rows)} tasks (0-{len(rows)-1})")
