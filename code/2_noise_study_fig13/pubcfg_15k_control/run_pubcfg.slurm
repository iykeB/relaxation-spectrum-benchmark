#!/bin/bash
#SBATCH --job-name=pinn_pubcfg
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --array=0-32%11
#SBATCH --output=logs/pubcfg_%A_%a.out
#SBATCH --error=logs/pubcfg_%A_%a.err

module purge
module load tensorflow-gpu/py311/2.17
cd $SLURM_SUBMIT_DIR
echo "job $SLURM_ARRAY_JOB_ID task $SLURM_ARRAY_TASK_ID on $SLURMD_NODENAME  start $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python run_task_pubcfg.py --task $SLURM_ARRAY_TASK_ID --reps 20
echo "end $(date)"
