"""Red de Hopfield: entrenamiento y recuperación.

Un patrón es un vector de N neuronas con valores -1 y +1. La recuperación es
asíncrona (una neurona a la vez), así la energía nunca sube y la red siempre
llega a un punto fijo.

Hay tres motores con el mismo algoritmo y el mismo resultado:
  "numpy"           versión base, bucle de Python
  "numba"           el mismo bucle compilado, un hilo
  "numba-paralelo"  compilado y con las entradas repartidas entre hilos
"""

import numpy as np
from numba import njit, prange

MOTORES = ("numpy", "numba", "numba-paralelo")

# |h| menor que esto es un empate: el redondeo no debe decidir el signo
TOL = 1e-9


def entrenar(patrones: np.ndarray, regla: str = "hebb") -> np.ndarray:
    """Matriz de pesos N x N a partir de patrones de forma (P, N).

    "hebb": la regla clásica, W = X^T X / N.
    "pinv": regla de la pseudoinversa, tolera patrones parecidos entre sí.
    La diagonal queda en cero (ninguna neurona se conecta consigo misma).
    """
    x = np.asarray(patrones, dtype=np.float64)
    if regla == "hebb":
        w = x.T @ x / x.shape[1]
    elif regla == "pinv":
        w = np.linalg.pinv(x) @ x
    else:
        raise ValueError(f"regla desconocida: {regla}")
    np.fill_diagonal(w, 0.0)
    # contigua en memoria: cada fila se recorre seguida al actualizar campos
    return np.ascontiguousarray((w + w.T) / 2)


def energia(w: np.ndarray, s: np.ndarray) -> float:
    s = np.asarray(s, dtype=np.float64)
    return float(-0.5 * s @ w @ s)


def _recuperar_numpy(w, estados, ordenes):
    barridos = np.zeros(len(estados), dtype=np.int64)
    for k, s in enumerate(estados):
        h = w @ s  # campo local de cada neurona
        for t, orden in enumerate(ordenes[k]):
            cambios = 0
            for i in orden:
                if h[i] > TOL:
                    nuevo = 1.0
                elif h[i] < -TOL:
                    nuevo = -1.0
                else:
                    continue  # empate: la neurona no cambia
                if nuevo != s[i]:
                    h += (nuevo - s[i]) * w[i]
                    s[i] = nuevo
                    cambios += 1
            barridos[k] = t + 1
            if cambios == 0:
                break
    return barridos


@njit(cache=True)
def _recuperar_uno(w, s, ordenes):
    n = s.shape[0]
    h = np.zeros(n)
    for i in range(n):
        for j in range(n):
            h[i] += w[i, j] * s[j]
    for t in range(ordenes.shape[0]):
        cambios = 0
        for i in ordenes[t]:
            if h[i] > TOL:
                nuevo = 1.0
            elif h[i] < -TOL:
                nuevo = -1.0
            else:
                continue
            if nuevo != s[i]:
                delta = nuevo - s[i]
                for j in range(n):
                    h[j] += delta * w[i, j]
                s[i] = nuevo
                cambios += 1
        if cambios == 0:
            return t + 1
    return ordenes.shape[0]


@njit(cache=True)
def _recuperar_numba(w, estados, ordenes):
    barridos = np.zeros(estados.shape[0], dtype=np.int64)
    for k in range(estados.shape[0]):
        barridos[k] = _recuperar_uno(w, estados[k], ordenes[k])
    return barridos


@njit(parallel=True, cache=True)
def _recuperar_paralelo(w, estados, ordenes):
    barridos = np.zeros(estados.shape[0], dtype=np.int64)
    for k in prange(estados.shape[0]):
        barridos[k] = _recuperar_uno(w, estados[k], ordenes[k])
    return barridos


_FUNCIONES = {
    "numpy": _recuperar_numpy,
    "numba": _recuperar_numba,
    "numba-paralelo": _recuperar_paralelo,
}


def ordenes_aleatorios(entradas: int, n: int, max_barridos: int, semilla: int) -> np.ndarray:
    """Orden de actualización de las neuronas, forma (entradas, max_barridos, N)."""
    rng = np.random.default_rng(semilla)
    base = np.broadcast_to(np.arange(n), (entradas, max_barridos, n))
    return rng.permuted(base, axis=2)


def recuperar(
    w: np.ndarray,
    entradas: np.ndarray,
    motor: str = "numba",
    max_barridos: int = 20,
    semilla: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Recupera patrones desde entradas de forma (K, N).

    Devuelve los estados finales (K, N) y los barridos usados por cada uno.
    """
    estados = np.array(entradas, dtype=np.float64, ndmin=2)  # copia
    ordenes = ordenes_aleatorios(len(estados), estados.shape[1], max_barridos, semilla)
    barridos = _FUNCIONES[motor](w, estados, ordenes)
    return estados.astype(np.int8), barridos
