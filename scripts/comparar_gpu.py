"""Tiempo de recuperar muchas entradas: Numba (CPU) contra JAX (CPU o GPU).

Los algoritmos no son idénticos (Numba asíncrono, JAX síncrono), por eso se
imprime también la exactitud de cada uno. Se toma la mejor de 3 repeticiones y
la compilación queda fuera.
"""

from time import perf_counter

import jax
import jax.numpy as jnp

from memoria import gpu, hopfield, patrones


def mejor(funcion, repeticiones=3):
    funcion()  # calentamiento: compila
    tiempos = []
    for _ in range(repeticiones):
        inicio = perf_counter()
        salida = funcion()
        tiempos.append(perf_counter() - inicio)
    return min(tiempos), salida


def main():
    print("dispositivos JAX:", jax.devices())
    for n, k in [(784, 256), (784, 4096), (2500, 4096)]:
        x = patrones.aleatorios(n // 20, n)
        w = hopfield.entrenar(x)
        originales = x[[i % len(x) for i in range(k)]]
        sucios = patrones.invertir_bits(originales, 0.2)
        wj, sj = jnp.asarray(w, jnp.float32), jnp.asarray(sucios, jnp.float32)

        t_cpu, (finales, _) = mejor(lambda: hopfield.recuperar(w, sucios, "numba-paralelo"))
        # block_until_ready: JAX trabaja en diferido; sin esto se mide de menos
        t_jax, salida = mejor(lambda: gpu.recordar_sincrono(wj, sj, 10).block_until_ready())
        print(
            f"N={n} entradas={k}: numba {t_cpu:.4f} s (exactitud {(finales == originales).mean():.4f}) | "
            f"jax {t_jax:.4f} s (exactitud {(jax.device_get(salida) == originales).mean():.4f})"
        )


if __name__ == "__main__":
    main()
