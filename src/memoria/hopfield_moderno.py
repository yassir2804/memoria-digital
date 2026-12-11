"""Red de Hopfield moderna (memoria asociativa densa).

Guarda los patrones tal cual, en una matriz M de forma (P, d), y recupera con

    estado <- softmax(beta * estado @ M.T) @ M

Es la regla de Ramsauer et al. (2020), "Hopfield Networks is All You Need": la misma cuenta
que la atención de un transformer. Con beta grande, un solo paso devuelve el recuerdo más
parecido; con beta chico, una mezcla de recuerdos.

Toda la cuenta son multiplicaciones de matrices, por eso es la versión que aprovecha la GPU.
Hay dos motores con el mismo resultado: "numpy" (CPU, referencia) y "jax" (CPU o GPU, el
que haya). Las consultas se procesan en bloques para no llenar la memoria con P muy grande.
"""

from functools import partial

import numpy as np

MOTORES = ("numpy", "jax")


def _softmax(a):
    a = a - a.max(axis=1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=1, keepdims=True)


def _bloque_numpy(m, q, beta, pasos):
    for _ in range(pasos):
        pesos = _softmax(beta * (q @ m.T))
        q = pesos @ m
    return q, pesos.argmax(axis=1)


def _bloque_jax_fabrica():
    import jax
    import jax.numpy as jnp

    @partial(jax.jit, static_argnames=("pasos",))
    def bloque(m, q, beta, pasos):
        for _ in range(pasos):
            pesos = jax.nn.softmax(beta * (q @ m.T), axis=1)
            q = pesos @ m
        return q, jnp.argmax(pesos, axis=1)

    return bloque


_JAX = {}


def recuperar(
    memorias: np.ndarray,
    consultas: np.ndarray,
    beta: float = 1.0,
    pasos: int = 1,
    motor: str = "jax",
    bloque: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Recupera desde consultas (K, d). Devuelve estados finales (K, d) y el índice del
    recuerdo que ganó la competencia en cada consulta (K,)."""
    m = np.asarray(memorias, dtype=np.float32)
    q = np.asarray(consultas, dtype=np.float32).reshape(-1, m.shape[1])
    finales, ganadores = [], []
    if motor == "numpy":
        for i in range(0, len(q), bloque):
            f, g = _bloque_numpy(m, q[i : i + bloque], beta, pasos)
            finales.append(f)
            ganadores.append(g)
    elif motor == "jax":
        import jax.numpy as jnp

        if "f" not in _JAX:
            _JAX["f"] = _bloque_jax_fabrica()
        mj = jnp.asarray(m)  # se copia una vez al dispositivo (GPU si hay)
        for i in range(0, len(q), bloque):
            parte = q[i : i + bloque]
            relleno = bloque - len(parte)  # mismo tamaño siempre: compila una sola vez
            if relleno:
                parte = np.concatenate([parte, np.zeros((relleno, m.shape[1]), np.float32)])
            f, g = _JAX["f"](mj, jnp.asarray(parte), np.float32(beta), pasos)
            finales.append(np.asarray(f)[: bloque - relleno])
            ganadores.append(np.asarray(g)[: bloque - relleno])
    else:
        raise ValueError(f"motor desconocido: {motor}")
    return np.concatenate(finales), np.concatenate(ganadores)
