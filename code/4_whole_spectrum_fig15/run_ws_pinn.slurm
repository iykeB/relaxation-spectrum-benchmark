#!/bin/bash
#SBATCH --job-name=ws_pinn
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --array=0-351%40
#SBATCH --output=logs/wsp_%A_%a.out
#SBATCH --error=logs/wsp_%A_%a.err
module purge
module load tensorflow-gpu/py311/2.17
cd $SLURM_SUBMIT_DIR
echo "job $SLURM_ARRAY_JOB_ID task $SLURM_ARRAY_TASK_ID on $SLURMD_NODENAME start $(date)"
python run_ws_pinn_task.py --task $SLURM_ARRAY_TASK_ID
echo "end $(date)"
