"""Writes tasks.csv: one row per SLURM array task.
Each task trains all repeats (default 20) for one (arm, m, noise level) together."""
import csv
from pinn_noise_core import M_VALUES

ETAS_MAIN = [0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10]   # 0 to 10 % relative noise
ETAS_GRID = [0.0, 0.01]                                           # grid control arm

rows = []
for m in M_VALUES:
    for eta in ETAS_MAIN:
        rows.append(("noise", "anchored", m, eta))
for m in M_VALUES:
    for eta in ETAS_GRID:
        rows.append(("gridctl", "window", m, eta))

with open("tasks.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["task_id", "arm", "grid", "m", "eta"])
    for i, r in enumerate(rows):
        w.writerow([i, *r])
print(f"wrote tasks.csv with {len(rows)} tasks (array indices 0-{len(rows)-1})")
