"""Ejercicio 1: memorizar (regla de Hebb) y medir la energía."""

import numpy as np


def pesos_hebb(patrones):
    """patrones: matriz (P, N) con -1 y +1. Devuelve W de forma (N, N)."""
    x = np.asarray(patrones, dtype=float)
    # 1a: W_ij = (1/N) * suma sobre patrones de x_i * x_j  ->  X^T X / N
    w = None  # <- completar
    raise NotImplementedError("TODO 1a: la matriz de Hebb, en una línea")
    # 1b (TODO): ninguna neurona se conecta consigo misma
    # <- completar (pista: np.fill_diagonal)
    return w


def energia(w, s):
    """E = -1/2 * s^T W s"""
    s = np.asarray(s, dtype=float)
    raise NotImplementedError("TODO 1c: la fórmula de la energía")
