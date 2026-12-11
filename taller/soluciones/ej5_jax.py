"""Ejercicio 5: muchas entradas a la vez con JAX (CPU o GPU). SOLUCIÓN.

Aquí la actualización es SÍNCRONA: todas las neuronas cambian a la vez. Es una
multiplicación de matrices, justo lo que una GPU hace bien.
"""

from functools import partial

import jax
import jax.numpy as jnp


@partial(jax.jit, static_argnames="pasos")  # 5a: compilar con XLA
def recordar_sincrono(w, estados, pasos=10):
    """w: (N, N); estados: (K, N). Devuelve los estados tras `pasos` actualizaciones."""

    def un_paso(s, _):
        # 5b: campos locales de TODAS las neuronas de TODAS las entradas
        h = s @ w
        # 5c: signo, y en empate se queda como estaba
        nuevo = jnp.where(h > 1e-6, 1.0, jnp.where(h < -1e-6, -1.0, s))
        return nuevo, None

    final, _ = jax.lax.scan(un_paso, estados, None, length=pasos)
    return final
