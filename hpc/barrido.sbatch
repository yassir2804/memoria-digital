#!/usr/bin/env bash
# Job array: cada tarea es una pareja (semilla, P). NO se envía directo: usar hpc/lanzar.sh,
# que calcula --array, la partición y los parámetros.
#SBATCH --job-name=hopfield-barrido
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=logs/barrido-%A_%a.out
#SBATCH --error=logs/barrido-%A_%a.err
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/hpc/comun.sh"

echo "job=$SLURM_JOB_ID tarea=$SLURM_ARRAY_TASK_ID nodo=$(hostname) cpus=$SLURM_CPUS_PER_TASK"
# ARGS_BARRIDO lo define hpc/lanzar.sh (misma línea que se usó para contar las tareas)
# shellcheck disable=SC2086
$PY scripts/barrido.py $ARGS_BARRIDO --tarea "$SLURM_ARRAY_TASK_ID"
