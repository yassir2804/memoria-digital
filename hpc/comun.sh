# Se carga con `source` desde los demás scripts: ubica el repo y elige cómo llamar a Python.
RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$RAIZ"

# Módulos del cluster, si hacen falta:  MODULOS="python/3.12" sbatch ...
if [ -n "${MODULOS:-}" ] && command -v module >/dev/null 2>&1; then
    # shellcheck disable=SC2086
    module load $MODULOS
fi

if [ -x "$RAIZ/.venv/bin/python" ]; then
    PY="$RAIZ/.venv/bin/python"
elif command -v uv >/dev/null 2>&1; then
    PY="uv run --no-sync python"
else
    PY="python3"
fi

# Numba usa tantos hilos como CPUs pidió Slurm (y 1 si no hay Slurm).
export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-${NUMBA_NUM_THREADS:-$(nproc)}}"
# que NumPy no compita con los hilos de Numba (los trabajos de ML los suben antes de cargar esto)
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false   # JAX en GPU: no reservar toda la memoria de golpe
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-$RAIZ/.numba_cache}"
