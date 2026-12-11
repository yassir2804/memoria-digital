"""Ejercicio 3: dañar un patrón y medir qué tan bien se recuperó. SOLUCIÓN."""

import numpy as np


def invertir_bits(patron, ruido, semilla=0):
    """Copia del patrón con exactamente round(ruido * N) bits invertidos."""
    rng = np.random.default_rng(semilla)
    s = np.array(patron)  # copia
    k = round(ruido * len(s))
    # 3a: elegir k posiciones distintas y cambiarles el signo
    posiciones = rng.choice(len(s), size=k, replace=False)
    s[posiciones] *= -1
    return s


def exactitud(original, recuperado):
    """Fracción de neuronas iguales (1.0 = perfecto, 0.5 = azar)."""
    # 3b
    return float(np.mean(np.asarray(original) == np.asarray(recuperado)))
