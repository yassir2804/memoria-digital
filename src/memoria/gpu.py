"""Recuperación síncrona por lotes con JAX; corre en GPU si JAX la encuentra.

Síncrona = todas las neuronas cambian a la vez. Es más rápida en GPU, pero a
diferencia de la asíncrona puede quedarse oscilando entre dos estados.
"""

from functools import partial

import jax
import jax.numpy as jnp


@partial(jax.jit, static_argnames="pasos")
def recordar_sincrono(w, estados, pasos: int = 10):
    """w: (N, N); estados: (K, N). Devuelve (K, N) tras `pasos` actualizaciones."""

    def un_paso(s, _):
        h = s @ w
        return jnp.where(h > 1e-6, 1.0, jnp.where(h < -1e-6, -1.0, s)), None

    final, _ = jax.lax.scan(un_paso, estados, None, length=pasos)
    return final
