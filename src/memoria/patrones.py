"""Patrones a memorizar (aleatorios, letras, MNIST) y formas de dañarlos."""

from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
RUTA_MNIST = RAIZ / "data" / "mnist.npz"

_LETRAS = {
    "A": ["..###..", ".#...#.", "#.....#", "#.....#", "#######", "#.....#", "#.....#"],
    "C": [".#####.", "#.....#", "#......", "#......", "#......", "#.....#", ".#####."],
    "H": ["#.....#", "#.....#", "#.....#", "#######", "#.....#", "#.....#", "#.....#"],
    "T": ["#######", "...#...", "...#...", "...#...", "...#...", "...#...", "...#..."],
    "X": ["#.....#", ".#...#.", "..#.#..", "...#...", "..#.#..", ".#...#.", "#.....#"],
}


def aleatorios(p: int, n: int, semilla: int = 0) -> np.ndarray:
    """P patrones de N bits independientes, valores -1 y +1."""
    rng = np.random.default_rng(semilla)
    return rng.choice(np.array([-1, 1], dtype=np.int8), size=(p, n))


def letras() -> np.ndarray:
    """Cinco letras de 28 x 28 (A, C, H, T, X), forma (5, 784)."""
    salida = []
    for filas in _LETRAS.values():
        img = np.array([[1 if c == "#" else -1 for c in f] for f in filas], dtype=np.int8)
        salida.append(np.kron(img, np.ones((4, 4), dtype=np.int8)).ravel())
    return np.stack(salida)


def hay_mnist() -> bool:
    return RUTA_MNIST.exists()


def mnist(p: int, semilla: int = 0) -> np.ndarray:
    """P dígitos de MNIST binarizados (-1/+1), alternando las clases 0 a 9."""
    if not hay_mnist():
        raise FileNotFoundError("Falta data/mnist.npz: corra scripts/descargar_mnist.py")
    with np.load(RUTA_MNIST) as datos:
        x, y = datos["x_train"], datos["y_train"]
    rng = np.random.default_rng(semilla)
    por_clase = [rng.permutation(np.flatnonzero(y == d)) for d in range(10)]
    indices = [por_clase[k % 10][k // 10] for k in range(p)]
    return np.where(x[indices] > 127, 1, -1).astype(np.int8).reshape(p, -1)


def invertir_bits(patrones: np.ndarray, ruido: float, semilla: int = 0) -> np.ndarray:
    """Copia con exactamente round(ruido * N) bits invertidos en cada patrón."""
    rng = np.random.default_rng(semilla)
    salida = np.array(patrones, dtype=np.int8, ndmin=2)  # copia
    n = salida.shape[1]
    k = round(ruido * n)
    for fila in salida:
        fila[rng.choice(n, size=k, replace=False)] *= -1
    return salida


def tapar(patrones: np.ndarray, fraccion: float = 0.5) -> np.ndarray:
    """Entrada incompleta: la parte inferior queda en 0 (neurona desconocida)."""
    salida = np.array(patrones, dtype=np.int8, ndmin=2)
    n = salida.shape[1]
    salida[:, n - round(fraccion * n) :] = 0
    return salida


def mnist_dividido() -> dict[str, np.ndarray]:
    """MNIST completo binarizado (-1/+1): entrenamiento (60 000) y prueba (10 000), con etiquetas.

    Los modelos aprenden solo con "x_train"; "x_test" son dígitos que nunca vieron.
    """
    if not hay_mnist():
        raise FileNotFoundError("Falta data/mnist.npz: corra scripts/descargar_mnist.py")
    with np.load(RUTA_MNIST) as d:
        return {
            k: (np.where(d[k] > 127, 1, -1).astype(np.int8).reshape(len(d[k]), -1) if k[0] == "x" else d[k])
            for k in ("x_train", "y_train", "x_test", "y_test")
        }
