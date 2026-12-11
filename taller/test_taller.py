"""Verifican los ejercicios.

    uv run pytest taller/test_taller.py -k ej1

Para probar las soluciones: variable de entorno TALLER=soluciones.
"""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

CARPETA = Path(__file__).parent
if os.environ.get("TALLER") == "soluciones":
    CARPETA = CARPETA / "soluciones"


def cargar(nombre):
    spec = importlib.util.spec_from_file_location(nombre, CARPETA / f"{nombre}.py")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


XI = np.array([1.0, 1.0, -1.0, -1.0])  # el ejemplo de 4 neuronas de la teoría
W4 = (np.outer(XI, XI) - np.eye(4)) / 4
SUCIO = np.array([1.0, -1.0, -1.0, -1.0])


def lote(p=3, n=64, k=3):
    rng = np.random.default_rng(1)
    x = rng.choice([-1.0, 1.0], size=(p, n))
    w = x.T @ x / n
    np.fill_diagonal(w, 0)
    sucios = x[:k].copy()
    sucios[:, :6] *= -1
    return x[:k], w, sucios


def test_ej1_pesos():
    np.testing.assert_allclose(cargar("ej1_pesos").pesos_hebb(XI[None, :]), W4)


def test_ej1_energia():
    ej = cargar("ej1_pesos")
    assert ej.energia(W4, SUCIO) == pytest.approx(0.0)
    assert ej.energia(W4, XI) == pytest.approx(-1.5)


def test_ej2_recordar():
    ej = cargar("ej2_recordar")
    np.testing.assert_array_equal(ej.recordar(W4, SUCIO), XI)
    originales, w, sucios = lote()
    np.testing.assert_array_equal(ej.recordar(w, sucios[0]), originales[0])


def test_ej3_ruido():
    ej = cargar("ej3_ruido")
    x = np.ones(100)
    y = ej.invertir_bits(x, 0.25, semilla=3)
    assert (y == -1).sum() == 25 and (x == 1).all()


def test_ej3_exactitud():
    assert cargar("ej3_ruido").exactitud(XI, SUCIO) == 0.75


def test_ej4_numba():
    ej = cargar("ej4_numba")
    assert hasattr(ej.recordar_lote, "py_func"), "falta compilar con Numba (TODO 4a)"
    originales, w, sucios = lote()
    np.testing.assert_array_equal(ej.recordar_lote(w, sucios.copy(), 20), originales)


def test_ej5_jax():
    ej = cargar("ej5_jax")
    assert hasattr(ej.recordar_sincrono, "lower"), "falta compilar con jax.jit (TODO 5a)"
    originales, w, sucios = lote()
    np.testing.assert_array_equal(np.asarray(ej.recordar_sincrono(w, sucios, pasos=5)), originales)
