"""Escalado en hilos: cuánto tarda Numba paralelo con 1, 2, 4... hilos.

Numba fija sus hilos al importarse, así que cada cantidad de hilos corre en un proceso
distinto (lo hace hpc/escalado.sbatch). Cada llamada agrega una fila al CSV.

    python scripts/escalado.py --hilos 4 --n 784 --consultas 512 --salida results/escalado.csv
"""

import argparse
import os
import platform
import sys

# antes de importar numba (memoria lo importa)
_previo = argparse.ArgumentParser(add_help=False)
_previo.add_argument("--hilos", type=int, default=1)
_hilos = _previo.parse_known_args()[0].hilos
os.environ["NUMBA_NUM_THREADS"] = str(_hilos)

from pathlib import Path  # noqa: E402
from time import perf_counter  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from memoria import hopfield, patrones  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--hilos", type=int, default=1)
    ap.add_argument("--n", type=int, default=784)
    ap.add_argument("--carga", type=float, default=0.1, help="P/N")
    ap.add_argument("--ruido", type=float, default=0.2)
    ap.add_argument("--consultas", type=int, default=512)
    ap.add_argument("--repeticiones", type=int, default=3)
    ap.add_argument("--salida", default="results/escalado.csv")
    a = ap.parse_args()

    x = patrones.aleatorios(max(1, int(a.carga * a.n)), a.n)
    w = hopfield.entrenar(x)
    entradas = patrones.invertir_bits(x[np.arange(a.consultas) % len(x)], a.ruido)

    pequeno = patrones.aleatorios(2, 16)  # compila antes de medir
    hopfield.recuperar(hopfield.entrenar(pequeno), pequeno, "numba-paralelo")

    tiempos = []
    for _ in range(a.repeticiones):
        t0 = perf_counter()
        hopfield.recuperar(w, entradas, "numba-paralelo")
        tiempos.append(perf_counter() - t0)

    fila = pl.DataFrame(
        {
            "nodo": platform.node(),
            "hilos": a.hilos,
            "n": a.n,
            "consultas": a.consultas,
            "segundos": min(tiempos),
        }
    )
    destino = Path(a.salida)
    destino.parent.mkdir(parents=True, exist_ok=True)
    nuevo = not destino.exists()
    with destino.open("a", encoding="utf-8") as f:
        f.write(fila.write_csv(include_header=nuevo))
    print(fila)


if __name__ == "__main__":
    main()
