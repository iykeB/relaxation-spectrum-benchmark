import csv, ws_core as W
ETAS = [0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10]
rows = [dict(task=i, case=c, m=m, eta=e) for i, (c, m, e) in enumerate((c, m, e) for c in W.CASES if c != "A0_original" for m in W.M_VALUES for e in ETAS)]
with open("tasks_ws_pinn.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
print(len(rows), "PINN tasks")
