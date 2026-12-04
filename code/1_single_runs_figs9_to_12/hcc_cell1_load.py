# ============================================================
# HCC Cell 1 — Load all DMA Excel files from disk
# No upload widget — reads directly from current directory
# ============================================================

import numpy as np
import pandas as pd
import os
import pickle

M_VALUES = [2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 100]

dma_data = {}

print("Loading DMA Excel files ...")
print(f"{'m':>5}  {'tau1':>8}  {'tau2':>10}  {'tau3':>12}  {'spacing (dec)':>14}  {'points':>7}")
print("-" * 65)

for m in M_VALUES:
    fname = f"DMA_m{m}.csv"

    if not os.path.exists(fname):
        print(f"  WARNING: {fname} not found — skipping m={m}")
        continue

    df = pd.read_csv(fname)
    df = df.rename(columns={
        df.columns[0]: "omega",
        df.columns[1]: "Gprime",
        df.columns[2]: "Gdoubleprime"
    })

    dma_data[m] = {
        "omega"  : df["omega"].values.astype(float),
        "Gp"     : df["Gprime"].values.astype(float),
        "Gpp"    : df["Gdoubleprime"].values.astype(float),
        "tau"    : np.array([m, m**2, m**3], dtype=float),
        "spacing": np.log10(m),
    }

    print(f"  {m:>3}  {m:>8}  {m**2:>10}  {m**3:>12}  "
          f"{np.log10(m):>14.4f}  {len(df):>7}")

print(f"\nLoaded {len(dma_data)} datasets successfully.")

# ── Save to disk so Cell 2 can load it without re-reading Excel
with open("dma_data.pkl", "wb") as f:
    pickle.dump(dma_data, f)
print("Saved: dma_data.pkl")
