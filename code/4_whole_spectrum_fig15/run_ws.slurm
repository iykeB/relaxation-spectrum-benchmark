#!/bin/bash
#SBATCH --job-name=wholespec
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=03:00:00
#SBATCH --array=0-989
#SBATCH --output=logs/ws_%A_%a.out
#SBATCH --error=logs/ws_%A_%a.err
module purge
module load tensorflow-gpu/py311/2.17
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
cd $SLURM_SUBMIT_DIR
echo "job $SLURM_ARRAY_JOB_ID task $SLURM_ARRAY_TASK_ID on $SLURMD_NODENAME start $(date)"
python run_ws_task.py --task $((SLURM_ARRAY_TASK_ID + ${OFFSET:-0}))
echo "end $(date)"
