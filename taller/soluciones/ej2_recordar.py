"""Ejercicio 2: recordar, una neurona a la vez (asíncrono). SOLUCIÓN."""

import numpy as np


def recordar(w, entrada, max_barridos=20, semilla=0):
    """Actualiza las neuronas hasta que ninguna cambie. Devuelve el estado final."""
    rng = np.random.default_rng(semilla)
    s = np.array(entrada, dtype=float)  # copia: no tocamos la entrada
    for _ in range(max_barridos):
        cambios = 0
        for i in rng.permutation(len(s)):  # un barrido: todas, en orden al azar
            # 2a: campo local, cuánto "empujan" las demás a la neurona i
            h = w[i] @ s
            # 2b: signo del campo; en empate (h = 0) la neurona no cambia
            nuevo = s[i] if abs(h) < 1e-9 else np.sign(h)
            if nuevo != s[i]:
                s[i] = nuevo
                cambios += 1
        # 2c: si un barrido entero no cambió nada, ya llegamos a un punto fijo
        if cambios == 0:
            break
    return s
