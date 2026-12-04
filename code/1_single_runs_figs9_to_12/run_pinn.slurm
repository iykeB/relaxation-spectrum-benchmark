#!/bin/bash
#SBATCH --job-name=pinn_spectrum
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=pinn_spectrum_%j.out
#SBATCH --error=pinn_spectrum_%j.err

# ── Load modules ─────────────────────────────────────────────
module purge
module load tensorflow-gpu/py311/2.17

# ── Move into project directory ──────────────────────────────
cd $SLURM_SUBMIT_DIR

# ── Print job info for log ───────────────────────────────────
echo "Job ID        : $SLURM_JOB_ID"
echo "Node          : $SLURMD_NODENAME"
echo "Start time    : $(date)"
echo "Directory     : $(pwd)"
echo "GPU info      : $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "--------------------------------------------"

# ── Run the three cells in sequence ──────────────────────────
echo "Running Cell 1 — loading data ..."
python hcc_cell1_load.py

echo "Running Cell 2 — PINN training loop ..."
python hcc_cell2_pinn_loop.py

echo "Running Cell 3 — plots and error figures ..."
python hcc_cell3_plots.py

echo "--------------------------------------------"
echo "End time : $(date)"
echo "All done."
