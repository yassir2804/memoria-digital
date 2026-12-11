import numpy as np
import pytest

from memoria import hopfield_moderno, patrones

jax = pytest.importorskip("jax")
from memoria import ml  # noqa: E402


def test_moderna_numpy_y_jax_coinciden():
    x = patrones.aleatorios(300, 256, semilla=1)
    q = patrones.invertir_bits(x[:50], 0.3, semilla=2)
    f1, g1 = hopfield_moderno.recuperar(x, q, beta=0.5, pasos=2, motor="numpy")
    f2, g2 = hopfield_moderno.recuperar(x, q, beta=0.5, pasos=2, motor="jax", bloque=16)
    assert (g1 == g2).all()
    assert np.allclose(f1, f2, atol=1e-4)


def test_moderna_guarda_mucho_mas_que_la_clasica():
    # 1000 patrones en 256 neuronas: 4 por neurona, imposible para la clásica (~0.14 por neurona)
    x = patrones.aleatorios(1000, 256, semilla=3)
    q = patrones.invertir_bits(x[:100], 0.2, semilla=4)
    _, ganador = hopfield_moderno.recuperar(x, q, beta=1.0)
    assert (ganador == np.arange(100)).mean() == 1.0


def test_autoencoder_aprende():
    x = ml.a01(patrones.aleatorios(8, 64, semilla=5)[np.arange(512) % 8])
    _, hist = ml.entrenar(x, epocas=4, lote=64, capas=(64, 32, 8), verbose=False)
    assert hist[-1]["perdida"] < hist[0]["perdida"]


def test_guardar_y_cargar(tmp_path):
    p = ml.iniciar(0, (16, 8, 4))
    ml.guardar(p, tmp_path / "ae.npz")
    q = ml.cargar(tmp_path / "ae.npz")
    x = np.random.default_rng(0).random((3, 16), dtype=np.float32)
    assert np.allclose(ml.reconstruir(p, x), ml.reconstruir(q, x))
