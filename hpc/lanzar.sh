#!/usr/bin/env bash
# Lanza trabajos en Slurm con parámetros. Se corre desde el nodo de login.
#
#   bash hpc/lanzar.sh prueba      # barrido diminuto: confirma que Slurm y el entorno andan
#   bash hpc/lanzar.sh completo    # barrido grande, un job array
#   bash hpc/lanzar.sh escalado    # tiempo vs. número de hilos en un nodo
#   bash hpc/lanzar.sh ml          # machine learning en CPU (autoencoder + Hopfield moderna)
#   bash hpc/lanzar.sh ml-gpu      # lo mismo en GPU (pide --gres=gpu:1)
#
# Para ml y ml-gpu:  ML_ARGS="tiempos"  o  ML_ARGS="capacidad --cargas 10,1000,60000"  (ver scripts/ml.py)
#   GPUS=gpu:1  cambia lo que se pide a --gres (por ejemplo, un tipo de GPU concreto)
#
# Variables (todas opcionales):
#   PARTICION=...  CUENTA=...  CPUS=4  TIEMPO=01:00:00  MODULOS="..."
#   DATOS=aleatorios|mnist  REGLA=hebb|pinv  CARGAS=...  RUIDOS=...  SEMILLAS=0-9
#   SIMULTANEAS=20      (máximo de tareas del array corriendo a la vez)
#   SOLO_MOSTRAR=1      (imprime el comando sbatch y no envía nada)
#
# Ejemplo:  PARTICION=<la-de-la-escuela> SEMILLAS=0-19 CPUS=8 bash hpc/lanzar.sh completo
set -euo pipefail
source "$(dirname "$0")/comun.sh"
modo="${1:-prueba}"
mkdir -p logs

comun=()
[ -n "${PARTICION:-}" ] && comun+=(--partition="$PARTICION")
[ -n "${CUENTA:-}" ] && comun+=(--account="$CUENTA")
[ -n "${CPUS:-}" ] && comun+=(--cpus-per-task="$CPUS")
[ -n "${TIEMPO:-}" ] && comun+=(--time="$TIEMPO")

enviar() {
    if [ "${SOLO_MOSTRAR:-0}" = 1 ]; then echo "sbatch $*"; else sbatch "$@"; fi
}

case "$modo" in
    prueba)
        ARGS="--datos aleatorios --n 256 --cargas 10,30 --ruidos 0,0.2 --semillas 0-1 --consultas 5 --salida results/prueba-slurm"
        TIEMPO="${TIEMPO:-00:10:00}"; CPUS="${CPUS:-2}"
        ;;
    completo)
        DATOS="${DATOS:-aleatorios}"
        REGLA="${REGLA:-hebb}"
        if [ "$DATOS" = mnist ]; then
            CARGAS="${CARGAS:-2,5,10,20,50,100}"; N=784
        else
            CARGAS="${CARGAS:-5,20,50,80,100,110,125,150,200}"; N="${N:-784}"
        fi
        RUIDOS="${RUIDOS:-0,0.1,0.2,0.3,0.4,0.45}"
        SEMILLAS="${SEMILLAS:-0-9}"
        ARGS="--datos $DATOS --regla $REGLA --n $N --cargas $CARGAS --ruidos $RUIDOS --semillas $SEMILLAS --salida results/barrido-$DATOS-$REGLA"
        ;;
    escalado)
        enviar "${comun[@]}" hpc/escalado.sbatch
        exit 0
        ;;
    ml)
        enviar "${comun[@]}" --export=ALL hpc/ml.sbatch
        exit 0
        ;;
    ml-gpu)
        enviar "${comun[@]}" ${GPUS:+--gres="$GPUS"} --export=ALL hpc/ml_gpu.sbatch
        exit 0
        ;;
    *) echo "modo desconocido: $modo (prueba | completo | escalado | ml | ml-gpu)"; exit 1 ;;
esac

# shellcheck disable=SC2086
total=$($PY scripts/barrido.py $ARGS --contar)
echo "tareas en el array: $total"
export ARGS_BARRIDO="$ARGS"
enviar "${comun[@]}" --array="0-$((total - 1))%${SIMULTANEAS:-20}" --export=ALL hpc/barrido.sbatch
echo "Cuando termine:  python scripts/unir_resultados.py ${ARGS##*--salida }"
