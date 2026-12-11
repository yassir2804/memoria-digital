#!/usr/bin/env bash
# Machine learning en GPU. Requiere el entorno con GPU=1 bash hpc/preparar.sh. Lanzar con:
#   PARTICION=<partición-con-gpu> bash hpc/lanzar.sh ml-gpu
#SBATCH --job-name=memoria-ml-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/ml-gpu-%j.out
#SBATCH --error=logs/ml-gpu-%j.err
set -euo pipefail
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
source "${SLURM_SUBMIT_DIR}/hpc/comun.sh"
echo "job=$SLURM_JOB_ID nodo=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-ninguna}"
nvidia-smi || echo "AVISO: nvidia-smi no respondió"
$PY -c "import jax; print('JAX ve:', jax.devices())"
# si JAX no ve la GPU, el trabajo corre igual en CPU: revisar la línea de arriba en el log
# shellcheck disable=SC2086
$PY scripts/ml.py ${ML_ARGS:-todo --salida results/ml-gpu}
