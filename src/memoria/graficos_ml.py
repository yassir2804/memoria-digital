"""Figuras de los experimentos de machine learning."""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

COLORES = {"clasica": "#888888", "moderna": "#1f77b4", "autoencoder": "#ff7f0e", "moderna-latente": "#2ca02c"}
NOMBRES = {
    "clasica": "Hopfield clásica (píxeles)",
    "moderna": "Hopfield moderna (píxeles)",
    "autoencoder": "Solo autoencoder",
    "moderna-latente": "Autoencoder + Hopfield moderna",
}


def contra_carga(resumen: pl.DataFrame, metrica: str, ruido: float, titulo: str):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    datos = resumen.filter(pl.col("ruido") == ruido)
    for modelo in NOMBRES:
        d = datos.filter(pl.col("modelo") == modelo).sort("p")
        if d.height and metrica in d.columns and d[metrica].null_count() < d.height:
            ax.plot(d["p"], d[metrica], "o-", color=COLORES[modelo], label=NOMBRES[modelo])
    ax.set_xscale("log")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("recuerdos guardados (P)")
    ax.set_ylabel(metrica.replace("_", " "))
    ax.set_title(f"{titulo} · ruido {ruido:.0%}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def contra_ruido(resumen: pl.DataFrame, metrica: str, p: int, titulo: str):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    datos = resumen.filter(pl.col("p") == p)
    for modelo in NOMBRES:
        d = datos.filter(pl.col("modelo") == modelo).sort("ruido")
        if d.height and metrica in d.columns and d[metrica].null_count() < d.height:
            ax.plot(d["ruido"], d[metrica], "o-", color=COLORES[modelo], label=NOMBRES[modelo])
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("ruido (fracción de píxeles invertidos)")
    ax.set_ylabel(metrica.replace("_", " "))
    ax.set_title(f"{titulo} · P = {p}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def consolidacion(df: pl.DataFrame):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for modelo in df["modelo"].unique(maintain_order=True):
        d = df.filter(pl.col("modelo") == modelo).sort("p")
        ax.plot(d["p"], d["exactitud"], "o-", label=modelo)
    ax.set_xscale("log")
    ax.set_xlabel("dígitos guardados en el hipocampo (P)")
    ax.set_ylabel("exactitud por píxel en dígitos NUEVOS")
    ax.set_title("Consolidación: la corteza aprende de las repeticiones")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def tiempos(df: pl.DataFrame):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for (motor, k), d in df.group_by(["motor", "consultas"], maintain_order=True):
        d = d.sort("p")
        ax.plot(d["p"], d["consultas_por_segundo"], "o-", label=f"{d['dispositivo'][0]} · {k} consultas")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("recuerdos guardados (P)")
    ax.set_ylabel("consultas por segundo")
    ax.set_title("Hopfield moderna: NumPy vs JAX")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def entrenamiento(historial: pl.DataFrame):
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.plot(historial["epoca"], historial["perdida"], "o-")
    ax.set_xlabel("época")
    ax.set_ylabel("pérdida (entropía cruzada)")
    ax.set_title("Entrenamiento del autoencoder")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def ejemplos(limpias, ruidosas, salidas: dict, titulo=""):
    """Filas: limpio, dañado y la respuesta de cada modelo."""
    filas = [("limpio", limpias), ("dañado", ruidosas)] + [(NOMBRES.get(k, k), v) for k, v in salidas.items()]
    n = len(limpias)
    fig, ejes = plt.subplots(len(filas), n, figsize=(1.2 * n, 1.25 * len(filas)))
    for i, (nombre, imgs) in enumerate(filas):
        for j in range(n):
            ax = ejes[i, j]
            ax.imshow(np.asarray(imgs[j]).reshape(28, 28), cmap="gray_r", vmin=-1, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(nombre, rotation=0, ha="right", va="center", fontsize=8)
    fig.suptitle(titulo)
    fig.tight_layout()
    return fig
