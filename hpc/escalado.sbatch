#!/usr/bin/env bash
# Un solo job, un nodo: mide 1,2,4,... hilos hasta los CPUs pedidos. Lanzar con hpc/lanzar.sh escalado.
#SBATCH --job-name=hopfield-escalado
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --output=logs/escalado-%j.out
#SBATCH --error=logs/escalado-%j.err
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/hpc/comun.sh"

SALIDA="${SALIDA:-results/escalado.csv}"
N="${N:-1600}"
CONSULTAS="${CONSULTAS:-1024}"
echo "job=$SLURM_JOB_ID nodo=$(hostname) cpus=$SLURM_CPUS_PER_TASK n=$N consultas=$CONSULTAS"

h=1
while [ "$h" -le "$SLURM_CPUS_PER_TASK" ]; do
    $PY scripts/escalado.py --hilos "$h" --n "$N" --consultas "$CONSULTAS" --salida "$SALIDA"
    h=$((h * 2))
done
# si los CPUs no son potencia de 2, mide también el total
if [ $(( (h / 2) )) -ne "$SLURM_CPUS_PER_TASK" ]; then
    $PY scripts/escalado.py --hilos "$SLURM_CPUS_PER_TASK" --n "$N" --consultas "$CONSULTAS" --salida "$SALIDA"
fi
