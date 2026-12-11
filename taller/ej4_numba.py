"""Ejercicio 4: el mismo recuerdo, compilado y en paralelo con Numba."""

import numpy as np
from numba import njit, prange


# TODO 4a: falta el decorador que compila y permite hilos
def recordar_lote(w, estados, max_barridos):
    """estados: (K, N) en float64; se modifica en el lugar. Orden fijo 0..N-1."""
    k, n = estados.shape
    # 4b: cada entrada es independiente de las otras -> se reparten entre hilos
    for e in range(k):  # TODO 4b: ¿qué range reparte este bucle entre hilos?
        s = estados[e]
        for _ in range(max_barridos):
            cambios = 0
            for i in range(n):  # dentro de una entrada NO se puede paralelizar
                h = 0.0
                for j in range(n):
                    # 4c: acumular el campo local
                    h += 0.0  # TODO 4c: ¿qué aporta la neurona j?
                if h > 1e-9 and s[i] < 0:
                    s[i] = 1.0
                    cambios += 1
                elif h < -1e-9 and s[i] > 0:
                    s[i] = -1.0
                    cambios += 1
            if cambios == 0:
                break
    return estados
