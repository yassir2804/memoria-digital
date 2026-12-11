"""Une los CSV parte-*.csv de un barrido, calcula el resumen y dibuja las figuras.

    python scripts/unir_resultados.py results/barrido
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import polars as pl

from memoria import experimentos, graficos


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    carpeta = Path(sys.argv[1] if len(sys.argv) > 1 else "results/barrido")
    partes = sorted(carpeta.glob("parte-*.csv"))
    if not partes:
        sys.exit(f"no hay parte-*.csv en {carpeta}")
    df = pl.concat([pl.read_csv(p) for p in partes])
    resumen = experimentos.resumir(df)
    df.write_csv(carpeta / "todo.csv")
    resumen.write_csv(carpeta / "resumen.csv")
    graficos.exactitud_vs_ruido(resumen).savefig(carpeta / "ruido.png", dpi=150)
    graficos.exactitud_vs_carga(resumen, teoria=df["datos"][0] == "aleatorios").savefig(
        carpeta / "carga.png", dpi=150
    )
    graficos.mapa_exito(resumen).savefig(carpeta / "mapa.png", dpi=150)
    print(f"{len(partes)} partes, {df.height} recuerdos -> {carpeta}")
    print(resumen)


if __name__ == "__main__":
    main()
