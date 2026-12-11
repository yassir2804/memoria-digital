"""Corre todos los experimentos y guarda CSV y figuras en results/.

    uv run python scripts/correr_experimentos.py
"""

import sys

import matplotlib

matplotlib.use("Agg")

from memoria import experimentos, graficos, patrones

SALIDA = patrones.RAIZ / "results"


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # tablas de Polars en Windows
    SALIDA.mkdir(exist_ok=True)
    conjuntos = {"aleatorios": {}}
    if patrones.hay_mnist():
        # los dígitos se parecen entre sí: la memoria se llena con mucho menos
        chicas = {"cargas": (2, 5, 10, 20, 50, 100)}
        conjuntos["mnist"] = chicas
        conjuntos["mnist-pinv"] = {**chicas, "regla": "pinv"}
    else:
        print("Sin data/mnist.npz: se omite MNIST (scripts/descargar_mnist.py)")

    for nombre, opciones in conjuntos.items():
        df = experimentos.barrido(datos=nombre.removesuffix("-pinv"), **opciones)
        resumen = experimentos.resumir(df)
        df.write_csv(SALIDA / f"{nombre}.csv")
        resumen.write_csv(SALIDA / f"{nombre}-resumen.csv")
        graficos.exactitud_vs_ruido(resumen).savefig(SALIDA / f"{nombre}-ruido.png", dpi=150)
        graficos.exactitud_vs_carga(resumen, teoria=nombre == "aleatorios").savefig(
            SALIDA / f"{nombre}-carga.png", dpi=150
        )
        graficos.mapa_exito(resumen).savefig(SALIDA / f"{nombre}-mapa.png", dpi=150)
        print(f"{nombre}: {df.height} recuerdos")

    t = experimentos.comparar_tiempos()
    t.write_csv(SALIDA / "tiempos.csv")
    graficos.tiempos(t).savefig(SALIDA / "tiempos.png", dpi=150)
    print(t)


if __name__ == "__main__":
    main()
