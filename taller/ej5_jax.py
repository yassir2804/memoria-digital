"""Ejercicio 5: muchas entradas a la vez con JAX (CPU o GPU).

Aquí la actualización es SÍNCRONA: todas las neuronas cambian a la vez. Es una
multiplicación de matrices, justo lo que una GPU hace bien.
"""

from functools import partial

import jax
import jax.numpy as jnp


# TODO 5a: compilar con jax.jit (pista: partial y static_argnames)
def recordar_sincrono(w, estados, pasos=10):
    """w: (N, N); estados: (K, N). Devuelve los estados tras `pasos` actualizaciones."""

    def un_paso(s, _):
        # 5b: campos locales de TODAS las neuronas de TODAS las entradas
        raise NotImplementedError("TODO 5b: h para todas las entradas, sin bucles")
        # 5c: signo, y en empate se queda como estaba
        nuevo = ...  # TODO 5c: jnp.where
        return nuevo, None

    final, _ = jax.lax.scan(un_paso, estados, None, length=pasos)
    return final
