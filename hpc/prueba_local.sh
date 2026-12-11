#!/usr/bin/env bash
# Prueba corta, sin Slurm: sirve en tu laptop o en el nodo de login/interactivo.
# Revisa que todo funcione ANTES de gastar horas de cluster.  Uso:  bash hpc/prueba_local.sh
set -euo pipefail
source "$(dirname "$0")/comun.sh"
SALIDA="${SALIDA:-results/prueba-local}"
rm -rf "$SALIDA"

echo "== 1/4 pruebas unitarias"
$PY -m pytest -q

echo "== 2/4 barrido chico en 2 tareas (como lo haría un job array)"
ARGS="--datos aleatorios --n 256 --cargas 10,30 --ruidos 0,0.2 --semillas 0 --consultas 5 --salida $SALIDA"
echo "tareas: $($PY scripts/barrido.py $ARGS --contar)"
for t in 0 1; do $PY scripts/barrido.py $ARGS --tarea "$t"; done

echo "== 3/4 unir resultados"
$PY scripts/unir_resultados.py "$SALIDA" | tail -8

echo "== 4/4 escalado con 1 y 2 hilos"
for h in 1 2; do
    $PY scripts/escalado.py --hilos "$h" --n 256 --consultas 64 --repeticiones 2 --salida "$SALIDA/escalado.csv" >/dev/null
done
cat "$SALIDA/escalado.csv"

echo "OK: todo corrió. Resultados en $SALIDA"
