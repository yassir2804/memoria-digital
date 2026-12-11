"""Ejercicio 3: dañar un patrón y medir qué tan bien se recuperó."""

import numpy as np


def invertir_bits(patron, ruido, semilla=0):
    """Copia del patrón con exactamente round(ruido * N) bits invertidos."""
    rng = np.random.default_rng(semilla)
    s = np.array(patron)  # copia
    k = round(ruido * len(s))
    # 3a: elegir k posiciones distintas y cambiarles el signo
    raise NotImplementedError("TODO 3a: usar rng.choice sin repetir posiciones")
    return s


def exactitud(original, recuperado):
    """Fracción de neuronas iguales (1.0 = perfecto, 0.5 = azar)."""
    # 3b
    raise NotImplementedError("TODO 3b: fracción de neuronas iguales")
