"""Barridos de carga y ruido, y medición de tiempos. Todo sale como DataFrame de Polars."""

from time import perf_counter

import numpy as np
import polars as pl

from . import hopfield, patrones

UMBRAL_EXITO = 0.99  # fracción de bits correctos para contar un recuerdo como logrado


def generar(datos: str, p: int, n: int, semilla: int) -> np.ndarray:
    if datos == "aleatorios":
        return patrones.aleatorios(p, n, semilla)
    if datos == "mnist":
        return patrones.mnist(p, semilla)
    raise ValueError(f"datos desconocidos: {datos}")


def barrido(
    datos: str = "aleatorios",
    cargas=(5, 20, 50, 80, 100, 110, 125, 150, 200),
    ruidos=(0.0, 0.1, 0.2, 0.3, 0.4, 0.45),
    n: int = 784,
    semillas=(0, 1, 2),
    consultas: int = 20,
    regla: str = "hebb",
    motor: str = "numba-paralelo",
) -> pl.DataFrame:
    """Una fila por recuerdo intentado: carga P, ruido, semilla y exactitud."""
    tablas = []
    for semilla in semillas:
        for p in cargas:
            x = generar(datos, p, n, semilla)
            w = hopfield.entrenar(x, regla)
            originales = x[: min(p, consultas)]
            for ruido in ruidos:
                entradas = patrones.invertir_bits(originales, ruido, semilla=1000 + semilla)
                finales, barridos = hopfield.recuperar(w, entradas, motor, semilla=semilla)
                exactitud = (finales == originales).mean(axis=1)
                tablas.append(
                    pl.DataFrame(
                        {
                            "datos": datos,
                            "regla": regla,
                            "n": x.shape[1],
                            "p": p,
                            "carga": p / x.shape[1],
                            "ruido": ruido,
                            "semilla": semilla,
                            "consulta": np.arange(len(originales)),
                            "exactitud": exactitud,
                            "exito": exactitud >= UMBRAL_EXITO,
                            "barridos": barridos,
                        }
                    )
                )
    return pl.concat(tablas)


def resumir(df: pl.DataFrame) -> pl.DataFrame:
    """Promedios por configuración."""
    claves = ["datos", "regla", "n", "p", "carga", "ruido"]
    return (
        df.group_by(claves)
        .agg(
            pl.col("exactitud").mean(),
            pl.col("exactitud").std().alias("desviacion"),
            pl.col("exito").mean().alias("tasa_exito"),
            pl.col("barridos").mean(),
        )
        .sort(claves)
    )


def comparar_tiempos(
    tamanos=(256, 784, 1600, 2500),
    carga: float = 0.1,
    ruido: float = 0.2,
    consultas: int = 64,
    repeticiones: int = 3,
) -> pl.DataFrame:
    """Tiempo de recuperar `consultas` entradas con cada motor (mejor de N repeticiones).

    La compilación de Numba se hace antes de medir y no entra en los tiempos.
    """
    calentamiento = patrones.aleatorios(2, 16)
    for motor in hopfield.MOTORES:
        hopfield.recuperar(hopfield.entrenar(calentamiento), calentamiento, motor)

    filas = []
    for n in tamanos:
        x = patrones.aleatorios(max(1, int(carga * n)), n)
        w = hopfield.entrenar(x)
        entradas = patrones.invertir_bits(x[np.arange(consultas) % len(x)], ruido)
        referencia = None
        for motor in hopfield.MOTORES:
            tiempos = []
            for _ in range(repeticiones):
                inicio = perf_counter()
                finales, _barridos = hopfield.recuperar(w, entradas, motor)
                tiempos.append(perf_counter() - inicio)
            if referencia is None:
                referencia, base = finales, min(tiempos)
            filas.append(
                {
                    "n": n,
                    "motor": motor,
                    "segundos": min(tiempos),
                    "aceleracion": base / min(tiempos),
                    "igual_a_base": bool((finales == referencia).all()),
                }
            )
    return pl.DataFrame(filas)
