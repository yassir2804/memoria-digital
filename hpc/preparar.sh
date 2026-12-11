#!/usr/bin/env bash
# Prepara el entorno de Python UNA vez, en el nodo de login. Uso:  bash hpc/preparar.sh
# Si el cluster tiene módulos de Python:  MODULOS="python/3.12" bash hpc/preparar.sh
# Para correr el machine learning en GPU (JAX con CUDA 12):  GPU=1 bash hpc/preparar.sh
set -euo pipefail
source "$(dirname "$0")/comun.sh"
EXTRA=ml
[ "${GPU:-0}" = 1 ] && EXTRA=gpu

if command -v uv >/dev/null 2>&1; then
    uv sync --python 3.12 --extra "$EXTRA"
else
    echo "uv no está instalado: uso venv + pip"
    python3 -m venv .venv
    .venv/bin/pip install --quiet --upgrade pip
    .venv/bin/pip install --quiet -e ".[$EXTRA]"
fi

.venv/bin/python -c "import numpy, numba, polars, jax; print('entorno listo: numba', numba.__version__, '| jax', jax.__version__, jax.devices())"
[ -f data/mnist.npz ] || .venv/bin/python scripts/descargar_mnist.py || echo "AVISO: no se pudo bajar MNIST; copiarlo a data/mnist.npz con scp"
echo "Siguiente: bash hpc/prueba_local.sh"
