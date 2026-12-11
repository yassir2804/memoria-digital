#!/usr/bin/env bash
# Machine learning en CPU: entrena el autoencoder y corre los experimentos. Lanzar con:
#   PARTICION=<...> bash hpc/lanzar.sh ml
#SBATCH --job-name=memoria-ml
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --output=logs/ml-%j.out
#SBATCH --error=logs/ml-%j.err
set -euo pipefail
# aquí NumPy y JAX sí deben usar todos los cores pedidos
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
source "${SLURM_SUBMIT_DIR}/hpc/comun.sh"
echo "job=$SLURM_JOB_ID nodo=$(hostname) cpus=$SLURM_CPUS_PER_TASK args=${ML_ARGS:-todo}"
# shellcheck disable=SC2086
$PY scripts/ml.py ${ML_ARGS:-todo --salida results/ml-cpu}
