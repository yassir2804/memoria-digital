"""Experimentos de machine learning con memoria asociativa, todo como DataFrames de Polars.

Modelos que se comparan (todos reciben el mismo dígito dañado):

  clasica          Hopfield de 1982 sobre píxeles, regla de Hebb (Numba)
  moderna          Hopfield moderna sobre píxeles (JAX)                    -> "hipocampo"
  autoencoder      solo el autoencoder entrenado, sin memoria              -> "corteza"
  moderna-latente  el autoencoder resume, la Hopfield moderna recuerda en
                   el espacio aprendido y el decodificador redibuja        -> hipocampo + corteza

Métricas:
  exactitud     fracción de píxeles iguales al dígito limpio
  identificado  el recuerdo que ganó es justo el que se dañó (solo con recuerdos guardados)
  misma_clase   el recuerdo que ganó es del mismo dígito (0-9) que la consulta
"""

from time import perf_counter

import numpy as np
import polars as pl

from . import hopfield, hopfield_moderno, ml, patrones

MODELOS = ("clasica", "moderna", "autoencoder", "moderna-latente")
BETA_PIXELES = 1.0   # sobre productos de vectores -1/+1 de 784 bits: casi siempre gana uno
BETA_LATENTE = 40.0  # sobre códigos normalizados (coseno entre -1 y 1)
MAX_P_CLASICA = 2000  # más allá, la clásica ya no recuerda nada y solo gasta tiempo


def _normalizar(z):
    return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-8)


def _cercano(salidas, memorias, bloque=2048):
    """Índice del recuerdo más parecido (máximo producto = mínima distancia de Hamming)."""
    m = memorias.astype(np.float32)
    return np.concatenate(
        [(salidas[i : i + bloque].astype(np.float32) @ m.T).argmax(axis=1) for i in range(0, len(salidas), bloque)]
    )


def responder(modelo, memorias, consultas, params=None, motor="jax", semilla=0):
    """Corre un modelo. Devuelve (salidas -1/+1 de forma (K, 784), índice del recuerdo ganador, segundos)."""
    t0 = perf_counter()
    if modelo == "clasica":
        w = hopfield.entrenar(memorias)
        salidas, _ = hopfield.recuperar(w, consultas, "numba-paralelo", semilla=semilla)
        ganador = _cercano(salidas, memorias)
    elif modelo == "moderna":
        finales, ganador = hopfield_moderno.recuperar(memorias, consultas, BETA_PIXELES, motor=motor)
        salidas = np.where(finales >= 0, 1, -1).astype(np.int8)
    elif modelo == "autoencoder":
        salidas = ml.a_pm1(ml.reconstruir(params, ml.a01(consultas)))
        ganador = _cercano(salidas, memorias)
    elif modelo == "moderna-latente":
        zm = _normalizar(ml.codificar(params, ml.a01(memorias)))
        zq = _normalizar(ml.codificar(params, ml.a01(consultas)))
        finales, ganador = hopfield_moderno.recuperar(zm, zq, BETA_LATENTE, motor=motor)
        # el decodificador dibuja el código del recuerdo ganador
        salidas = ml.a_pm1(ml.decodificar(params, ml.codificar(params, ml.a01(memorias[ganador]))))
    else:
        raise ValueError(modelo)
    return salidas, ganador, perf_counter() - t0


def capacidad(datos, params, cargas, ruidos, modelos=MODELOS, consultas=200, semilla=0, motor="jax"):
    """Recuerdos GUARDADOS y dañados: ¿cuántos puede guardar cada modelo y cuánto ruido aguanta?"""
    rng = np.random.default_rng(semilla)
    orden = rng.permutation(len(datos["x_train"]))
    filas = []
    for p in cargas:
        idx = orden[:p]
        memorias, etiquetas = datos["x_train"][idx], datos["y_train"][idx]
        objetivo = rng.choice(p, size=min(p, consultas), replace=False)
        for ruido in ruidos:
            entradas = patrones.invertir_bits(memorias[objetivo], ruido, semilla=1000 + semilla)
            for modelo in modelos:
                if modelo == "clasica" and p > MAX_P_CLASICA:
                    continue
                salidas, ganador, seg = responder(modelo, memorias, entradas, params, motor, semilla)
                filas.append(
                    pl.DataFrame(
                        {
                            "experimento": "capacidad",
                            "modelo": modelo,
                            "p": p,
                            "ruido": ruido,
                            "semilla": semilla,
                            "exactitud": (salidas == memorias[objetivo]).mean(axis=1),
                            "identificado": ganador == objetivo,
                            "misma_clase": etiquetas[ganador] == etiquetas[objetivo],
                            "segundos_lote": seg,
                        }
                    )
                )
    return pl.concat(filas)


def generalizacion(datos, params, cargas, ruidos, modelos=MODELOS, consultas=1000, semilla=0, motor="jax"):
    """Dígitos de PRUEBA (nunca guardados ni vistos): ¿la memoria reconoce de qué dígito se trata?

    La predicción es la etiqueta del recuerdo ganador: la memoria funciona como clasificador.
    """
    rng = np.random.default_rng(semilla)
    orden = rng.permutation(len(datos["x_train"]))
    prueba = rng.choice(len(datos["x_test"]), size=consultas, replace=False)
    limpias, etiquetas_q = datos["x_test"][prueba], datos["y_test"][prueba]
    filas = []
    for p in cargas:
        memorias, etiquetas = datos["x_train"][orden[:p]], datos["y_train"][orden[:p]]
        for ruido in ruidos:
            entradas = patrones.invertir_bits(limpias, ruido, semilla=2000 + semilla)
            for modelo in modelos:
                if modelo == "clasica" and p > MAX_P_CLASICA:
                    continue
                salidas, ganador, seg = responder(modelo, memorias, entradas, params, motor, semilla)
                filas.append(
                    pl.DataFrame(
                        {
                            "experimento": "generalizacion",
                            "modelo": modelo,
                            "p": p,
                            "ruido": ruido,
                            "semilla": semilla,
                            "exactitud": (salidas == limpias).mean(axis=1),
                            "misma_clase": etiquetas[ganador] == etiquetas_q,
                            "segundos_lote": seg,
                        }
                    )
                )
    return pl.concat(filas)


def consolidacion(datos, cargas, repeticiones=20000, ruido=0.2, epocas=15, consultas=1000, semilla=0, verbose=False):
    """Inspirado en Spens y Burgess (2024): el hipocampo guarda, la corteza aprende de sus repeticiones.

    1. El "hipocampo" (Hopfield moderna) guarda P dígitos.
    2. Se le dan entradas de puro ruido y devuelve recuerdos: son las "repeticiones" (como al dormir).
    3. Una "corteza" (autoencoder) se entrena SOLO con esas repeticiones, sin ver los dígitos reales.
    4. Se prueban ambos con dígitos nuevos dañados. Referencia: un autoencoder entrenado
       directamente con los P dígitos.
    """
    rng = np.random.default_rng(semilla)
    orden = rng.permutation(len(datos["x_train"]))
    prueba = rng.choice(len(datos["x_test"]), size=consultas, replace=False)
    limpias = datos["x_test"][prueba]
    entradas = patrones.invertir_bits(limpias, ruido, semilla=3000 + semilla)
    filas = []
    for p in cargas:
        memorias = datos["x_train"][orden[:p]]
        semillas_ruido = rng.choice(np.array([-1, 1], np.int8), size=(repeticiones, memorias.shape[1]))
        replay, _ = hopfield_moderno.recuperar(memorias, semillas_ruido, BETA_PIXELES, pasos=3)
        replay = np.where(replay >= 0, 1, -1).astype(np.int8)
        distintos = len(np.unique(replay, axis=0))

        hipocampo, _, _ = responder("moderna", memorias, entradas)
        corteza, hist_c = ml.entrenar(ml.a01(replay), epocas=epocas, semilla=semilla, verbose=verbose)
        directo, hist_d = ml.entrenar(ml.a01(np.resize(memorias, replay.shape)), epocas=epocas, semilla=semilla, verbose=verbose)
        for nombre, salida in (
            ("hipocampo (Hopfield)", hipocampo),
            ("corteza (aprende de repeticiones)", ml.a_pm1(ml.reconstruir(corteza, ml.a01(entradas)))),
            ("autoencoder con datos reales", ml.a_pm1(ml.reconstruir(directo, ml.a01(entradas)))),
        ):
            filas.append(
                {
                    "experimento": "consolidacion",
                    "modelo": nombre,
                    "p": p,
                    "ruido": ruido,
                    "semilla": semilla,
                    "repeticiones": repeticiones,
                    "recuerdos_distintos_repetidos": distintos,
                    "exactitud": float((salida == limpias).mean()),
                }
            )
    return pl.DataFrame(filas)


def tiempos(cargas=(1000, 10000, 60000), consultas=(1000, 10000), repeticiones=3, semilla=0):
    """Hopfield moderna: NumPy (CPU) contra JAX (GPU si hay). La compilación queda fuera."""
    datos = patrones.mnist_dividido()
    disp = ml.dispositivo()
    pequeno = datos["x_train"][:10]
    hopfield_moderno.recuperar(pequeno, pequeno, motor="jax")  # compila
    filas = []
    for p in cargas:
        memorias = datos["x_train"][:p]
        for k in consultas:
            entradas = patrones.invertir_bits(datos["x_test"][np.arange(k) % len(datos["x_test"])], 0.2, semilla)
            base = None
            for motor in hopfield_moderno.MOTORES:
                hopfield_moderno.recuperar(memorias, entradas[:1024], motor=motor)  # calienta
                medidas = []
                for _ in range(repeticiones):
                    t0 = perf_counter()
                    hopfield_moderno.recuperar(memorias, entradas, motor=motor)
                    medidas.append(perf_counter() - t0)
                mejor = min(medidas)
                base = base or mejor
                filas.append(
                    {
                        "p": p,
                        "consultas": k,
                        "motor": motor,
                        "dispositivo": disp if motor == "jax" else "cpu:numpy",
                        "segundos": mejor,
                        "aceleracion": base / mejor,
                        "consultas_por_segundo": k / mejor,
                    }
                )
    return pl.DataFrame(filas)


def resumir(df: pl.DataFrame) -> pl.DataFrame:
    metricas = [c for c in ("exactitud", "identificado", "misma_clase") if c in df.columns]
    return (
        df.group_by(["experimento", "modelo", "p", "ruido"])
        .agg([pl.col(c).cast(pl.Float64).mean() for c in metricas] + [pl.len().alias("n")])
        .sort(["experimento", "modelo", "p", "ruido"])
    )
