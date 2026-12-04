"""Task list: every case x spacing x noise level, noise draws split into chunks of CHUNK."""
import csv, ws_core as W
ETAS = [0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10]; REPS = 20; CHUNK = 4
rows = []
for case in W.CASES:
    for m in W.M_VALUES:
        for eta in ETAS:
            nrep = 1 if eta == 0 else REPS
            for r0 in range(0, nrep, CHUNK):
                rows.append(dict(task=len(rows), case=case, m=m, eta=eta, rep0=r0, rep1=min(nrep, r0 + CHUNK)))
with open("tasks_ws.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
print(len(rows), "tasks")
