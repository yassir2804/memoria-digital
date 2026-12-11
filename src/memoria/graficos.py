"""Figuras del proyecto. Cada función devuelve la figura de Matplotlib."""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl


def ejemplos(originales, alterados, recuperados, titulo: str = ""):
    """Una fila por patrón: original, alterado y recuperado."""
    filas = len(originales)
    lado = int(np.sqrt(originales.shape[1]))
    fig, ejes = plt.subplots(filas, 3, figsize=(5, 1.7 * filas), squeeze=False)
    for i in range(filas):
        for j, img in enumerate((originales[i], alterados[i], recuperados[i])):
            ejes[i, j].imshow(img.reshape(lado, lado), cmap="gray_r", vmin=-1, vmax=1)
            ejes[i, j].set_xticks([])
            ejes[i, j].set_yticks([])
    for j, nombre in enumerate(("original", "alterado", "recuperado")):
        ejes[0, j].set_title(nombre)
    fig.suptitle(titulo)
    fig.tight_layout()
    return fig


def _lineas(resumen: pl.DataFrame, x: str, por: str, etiqueta: str, xlabel: str):
    fig, eje = plt.subplots(figsize=(7, 4.5))
    valores = resumen[por].unique().sort().to_list()
    colores = plt.cm.viridis(np.linspace(0, 0.9, len(valores)))
    for valor, color in zip(valores, colores):
        parte = resumen.filter(pl.col(por) == valor).sort(x)
        eje.plot(parte[x], parte["exactitud"], "o-", color=color, label=etiqueta.format(valor))
    eje.set_xlabel(xlabel)
    eje.set_ylabel("exactitud media (fracción de bits correctos)")
    eje.legend(fontsize=8)
    eje.grid(alpha=0.3)
    return fig, eje


def exactitud_vs_ruido(resumen: pl.DataFrame):
    fig, _ = _lineas(resumen, "ruido", "p", "P = {}", "fracción de bits invertidos")
    fig.tight_layout()
    return fig


def exactitud_vs_carga(resumen: pl.DataFrame, teoria: bool = True):
    fig, eje = _lineas(resumen, "carga", "ruido", "ruido = {:.0%}", "carga P / N")
    if teoria:
        eje.axvline(0.138, color="red", ls="--", lw=1)
        eje.text(0.14, eje.get_ylim()[0] + 0.02, "capacidad teórica ≈ 0.138", color="red", fontsize=8)
    fig.tight_layout()
    return fig


def mapa_exito(resumen: pl.DataFrame):
    """Tasa de recuerdos logrados para cada combinación de P y ruido."""
    tabla = resumen.pivot(on="ruido", index="p", values="tasa_exito").sort("p")
    ruidos = tabla.columns[1:]
    z = tabla.select(ruidos).to_numpy()
    fig, eje = plt.subplots(figsize=(7, 4.5))
    img = eje.imshow(z, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=1)
    eje.set_xticks(range(len(ruidos)), [f"{float(r):.0%}" for r in ruidos])
    eje.set_yticks(range(len(tabla)), tabla["p"].to_list())
    eje.set_xlabel("ruido")
    eje.set_ylabel("patrones almacenados (P)")
    fig.colorbar(img, label="tasa de éxito")
    fig.tight_layout()
    return fig


def tiempos(df: pl.DataFrame):
    fig, eje = plt.subplots(figsize=(7, 4.5))
    for motor in df["motor"].unique(maintain_order=True):
        parte = df.filter(pl.col("motor") == motor)
        eje.plot(parte["n"], parte["segundos"], "o-", label=motor)
    eje.set_xscale("log")
    eje.set_yscale("log")
    eje.set_xlabel("neuronas (N)")
    eje.set_ylabel("segundos")
    eje.legend()
    eje.grid(alpha=0.3, which="both")
    fig.tight_layout()
    return fig
