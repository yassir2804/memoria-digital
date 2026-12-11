import numpy as np
import pytest

from memoria import hopfield, patrones


@pytest.mark.parametrize("motor", hopfield.MOTORES)
def test_sin_ruido_el_patron_es_estable(motor):
    x = patrones.aleatorios(5, 256)
    finales, _ = hopfield.recuperar(hopfield.entrenar(x), x, motor)
    assert (finales == x).all()


@pytest.mark.parametrize("motor", hopfield.MOTORES)
def test_corrige_ruido_con_poca_carga(motor):
    x = patrones.aleatorios(5, 256)
    sucios = patrones.invertir_bits(x, 0.2)
    finales, _ = hopfield.recuperar(hopfield.entrenar(x), sucios, motor)
    assert (finales == x).all()


def test_los_motores_coinciden_aun_con_memoria_saturada():
    x = patrones.aleatorios(60, 200)
    w = hopfield.entrenar(x)
    sucios = patrones.invertir_bits(x[:10], 0.3)
    base, b_base = hopfield.recuperar(w, sucios, "numpy")
    for motor in hopfield.MOTORES[1:]:
        finales, barridos = hopfield.recuperar(w, sucios, motor)
        assert (finales == base).all()
        assert (barridos == b_base).all()


def test_la_energia_no_sube():
    x = patrones.aleatorios(30, 128)
    w = hopfield.entrenar(x)
    sucios = patrones.invertir_bits(x[:8], 0.35)
    finales, _ = hopfield.recuperar(w, sucios)
    for antes, despues in zip(sucios, finales):
        assert hopfield.energia(w, despues) <= hopfield.energia(w, antes) + 1e-9


def test_invertir_bits_es_exacto_y_reproducible():
    x = patrones.aleatorios(3, 100)
    a = patrones.invertir_bits(x, 0.25, semilla=7)
    assert ((a != x).sum(axis=1) == 25).all()
    assert (a == patrones.invertir_bits(x, 0.25, semilla=7)).all()


def test_pinv_guarda_letras_parecidas():
    x = patrones.letras()
    finales, _ = hopfield.recuperar(hopfield.entrenar(x, "pinv"), x)
    assert np.array_equal(finales, x)
