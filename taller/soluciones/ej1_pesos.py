"""Ejercicio 1: memorizar (regla de Hebb) y medir la energía. SOLUCIÓN."""

import numpy as np


def pesos_hebb(patrones):
    """patrones: matriz (P, N) con -1 y +1. Devuelve W de forma (N, N)."""
    x = np.asarray(patrones, dtype=float)
    # 1a: W_ij = (1/N) * suma sobre patrones de x_i * x_j  ->  X^T X / N
    w = x.T @ x / x.shape[1]
    # 1b: ninguna neurona se conecta consigo misma
    np.fill_diagonal(w, 0.0)
    return w


def energia(w, s):
    """E = -1/2 * s^T W s"""
    s = np.asarray(s, dtype=float)
    return -0.5 * s @ w @ s
