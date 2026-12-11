#!/usr/bin/env bash
# Comparación CPU contra GPU en Kabré, con el entorno Python4HPC de la escuela.
#   mkdir -p logs && sbatch hpc/gpu.sbatch
#SBATCH --job-name=hopfield-gpu
#SBATCH --partition=nukwa-v100
#SBATCH --cpus-per-task=4
#SBATCH --time=00:15:00
#SBATCH --output=logs/gpu-%j.out
#SBATCH --error=logs/gpu-%j.err
set -eo pipefail
[ "$(type -t module)" = function ] || source /etc/profile.d/modules.sh
module load mamba/Python4HPC
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD/src"
export XLA_PYTHON_CLIENT_PREALLOCATE=false   # la GPU se comparte con otros
export NUMBA_NUM_THREADS="$SLURM_CPUS_PER_TASK"
nvidia-smi -L
python scripts/comparar_gpu.py
