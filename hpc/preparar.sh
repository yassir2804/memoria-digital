#!/usr/bin/env bash
# Prepara el entorno de Python UNA vez, en el nodo de login. Uso:  bash hpc/preparar.sh
# Si el cluster tiene módulos de Python:  MODULOS="python/3.12" bash hpc/preparar.sh
set -euo pipefail
source "$(dirname "$0")/comun.sh"

if command -v uv >/dev/null 2>&1; then
    uv sync --python 3.12
else
    echo "uv no está instalado: uso venv + pip"
    python3 -m venv .venv
    .venv/bin/pip install --quiet --upgrade pip
    .venv/bin/pip install --quiet -e .
fi

.venv/bin/python -c "import numpy, numba, polars; print('entorno listo: numba', numba.__version__)"
echo "Siguiente: bash hpc/prueba_local.sh"
