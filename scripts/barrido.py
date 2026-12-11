"""Barrido de carga y ruido, partido en tareas independientes para un job array de Slurm.

Una tarea = una pareja (semilla, carga P). Cada tarea escribe su propio CSV, así que no
hay nada que sincronizar entre nodos.

    # ¿cuántas tareas salen?  (sirve para --array=0-(N-1))
    python scripts/barrido.py --datos aleatorios --cargas 20,80,125 --semillas 0-4 --contar

    # correr la tarea 7 (en Slurm: --tarea $SLURM_ARRAY_TASK_ID)
    python scripts/barrido.py --datos aleatorios --cargas 20,80,125 --semillas 0-4 --tarea 7

    # sin --tarea corre todo en una sola pasada (prueba local)
"""

import argparse
import itertools
import os
import platform
import sys
from pathlib import Path

from memoria import experimentos, patrones


def lista(texto: str, tipo=float):
    """'0.1,0.2' -> [0.1, 0.2];  '0-4' -> [0, 1, 2, 3, 4] (solo enteros)."""
    if tipo is int and "-" in texto and "," not in texto:
        a, b = texto.split("-")
        return list(range(int(a), int(b) + 1))
    return [tipo(x) for x in texto.split(",")]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--datos", default="aleatorios", choices=["aleatorios", "mnist"])
    ap.add_argument("--regla", default="hebb", choices=["hebb", "pinv"])
    ap.add_argument("--motor", default="numba-paralelo", choices=["numpy", "numba", "numba-paralelo"])
    ap.add_argument("--n", type=int, default=784, help="neuronas (MNIST exige 784)")
    ap.add_argument("--cargas", default="5,20,50,80,100,125", help="patrones P, separados por coma")
    ap.add_argument("--ruidos", default="0,0.1,0.2,0.3,0.4,0.45")
    ap.add_argument("--semillas", default="0-2", help="'0-4' o '0,3,7'")
    ap.add_argument("--consultas", type=int, default=20, help="recuerdos que se intentan por P")
    ap.add_argument("--salida", default="results/barrido")
    ap.add_argument("--tarea", type=int, help="índice de tarea (SLURM_ARRAY_TASK_ID)")
    ap.add_argument("--contar", action="store_true", help="imprime cuántas tareas hay y sale")
    a = ap.parse_args()

    cargas = lista(a.cargas, int)
    ruidos = lista(a.ruidos, float)
    semillas = lista(a.semillas, int)
    tareas = list(itertools.product(semillas, cargas))  # (semilla, P)

    if a.contar:
        print(len(tareas))
        return

    if a.tarea is None:
        elegidas = list(enumerate(tareas))
    elif 0 <= a.tarea < len(tareas):
        elegidas = [(a.tarea, tareas[a.tarea])]
    else:
        sys.exit(f"tarea {a.tarea} fuera de rango (hay {len(tareas)}: 0-{len(tareas) - 1})")

    salida = Path(a.salida)
    salida.mkdir(parents=True, exist_ok=True)
    print(
        f"nodo={platform.node()} hilos_numba={os.environ.get('NUMBA_NUM_THREADS', 'auto')} "
        f"tareas={len(elegidas)}/{len(tareas)}",
        flush=True,
    )

    for k, (semilla, p) in elegidas:
        df = experimentos.barrido(
            datos=a.datos, cargas=(p,), ruidos=ruidos, n=a.n, semillas=(semilla,),
            consultas=a.consultas, regla=a.regla, motor=a.motor,
        )
        destino = salida / f"parte-{k:04d}.csv"
        df.write_csv(destino)
        print(f"tarea {k}: semilla={semilla} P={p} -> {destino} ({df.height} filas)", flush=True)


if __name__ == "__main__":
    main()
