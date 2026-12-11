"""Experimentos de machine learning: entrena el autoencoder y corre los experimentos.

    python scripts/ml.py todo --rapido            # prueba local, un par de minutos
    python scripts/ml.py todo                     # versión completa (cluster)
    python scripts/ml.py entrenar --epocas 30
    python scripts/ml.py capacidad --cargas 10,100,1000,10000,60000
    python scripts/ml.py generalizacion
    python scripts/ml.py consolidacion
    python scripts/ml.py tiempos                  # NumPy vs JAX (en GPU si el nodo tiene)

Todo queda en --salida (por defecto results/ml): CSV, figuras y los pesos entrenados.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from memoria import experimentos_ml as ex  # noqa: E402
from memoria import graficos_ml as gr  # noqa: E402
from memoria import ml, patrones  # noqa: E402

COMPLETO = {
    "epocas": 30,
    "cargas": "10,100,1000,10000,60000",
    "ruidos": "0,0.1,0.2,0.3,0.4",
    "semillas": "0-2",
    "consultas": 500,
    "cargas_consolidacion": "10,100,1000,10000",
    "repeticiones": 30000,
}
RAPIDO = {
    "epocas": 3,
    "cargas": "10,100,1000",
    "ruidos": "0,0.2,0.4",
    "semillas": "0",
    "consultas": 100,
    "cargas_consolidacion": "10,100",
    "repeticiones": 3000,
}


def lista(texto, tipo=float):
    if tipo is int and "-" in texto and "," not in texto:
        a, b = texto.split("-")
        return list(range(int(a), int(b) + 1))
    return [tipo(x) for x in texto.split(",")]


def guardar_fig(fig, ruta):
    fig.savefig(ruta, dpi=150)
    matplotlib.pyplot.close(fig)


def cmd_entrenar(a, datos, salida):
    print(f"Entrenando autoencoder en {ml.dispositivo()} con {len(datos['x_train'])} dígitos, {a.epocas} épocas")
    params, hist = ml.entrenar(ml.a01(datos["x_train"]), epocas=a.epocas, semilla=0, capas=tuple(lista(a.capas, int)))
    ml.guardar(params, salida / "autoencoder.npz")
    h = pl.DataFrame(hist)
    h.write_csv(salida / "entrenamiento.csv")
    guardar_fig(gr.entrenamiento(h), salida / "entrenamiento.png")
    # qué tan bien limpia dígitos que nunca vio
    limpias = datos["x_test"][:2000]
    for r in (0.1, 0.2, 0.3):
        rec = ml.a_pm1(ml.reconstruir(params, ml.a01(patrones.invertir_bits(limpias, r, 7))))
        print(f"  prueba (dígitos nuevos), ruido {r:.0%}: exactitud por píxel {(rec == limpias).mean():.3f}")
    return params


def obtener_params(a, datos, salida):
    ruta = salida / "autoencoder.npz"
    if ruta.exists() and a.comando != "entrenar":
        print(f"Usando pesos guardados: {ruta}")
        return ml.cargar(ruta)
    return cmd_entrenar(a, datos, salida)


def cmd_barrido(nombre, funcion, a, datos, params, salida):
    cargas, ruidos = lista(a.cargas, int), lista(a.ruidos)
    tablas = []
    for s in lista(a.semillas, int):
        print(f"{nombre}: semilla {s}", flush=True)
        tablas.append(funcion(datos, params, cargas, ruidos, consultas=a.consultas, semilla=s, motor=a.motor))
    df = pl.concat(tablas)
    resumen = ex.resumir(df)
    df.write_csv(salida / f"{nombre}.csv")
    resumen.write_csv(salida / f"{nombre}-resumen.csv")
    metrica = "identificado" if nombre == "capacidad" else "misma_clase"
    titulo = "Recuperar el recuerdo exacto" if nombre == "capacidad" else "Reconocer dígitos nuevos"
    ruido_ref = 0.2 if 0.2 in ruidos else ruidos[len(ruidos) // 2]
    guardar_fig(gr.contra_carga(resumen, metrica, ruido_ref, titulo), salida / f"{nombre}-carga.png")
    guardar_fig(gr.contra_carga(resumen, "exactitud", ruido_ref, titulo + " (píxeles)"), salida / f"{nombre}-carga-pixeles.png")
    p_ref = 100 if 100 in cargas else cargas[0]
    guardar_fig(gr.contra_ruido(resumen, metrica, p_ref, titulo), salida / f"{nombre}-ruido.png")
    with pl.Config(tbl_rows=60, tbl_cols=10):
        print(resumen.filter(pl.col("ruido") == ruido_ref))
    return df


def cmd_ejemplos(datos, params, salida):
    memorias = datos["x_train"][:1000]
    idx = np.array([1, 3, 5, 7, 2, 0, 13, 15])
    limpias = memorias[idx]
    ruidosas = patrones.invertir_bits(limpias, 0.3, 11)
    salidas = {m: ex.responder(m, memorias, ruidosas, params)[0] for m in ex.MODELOS}
    guardar_fig(gr.ejemplos(limpias, ruidosas, salidas, "Recuerdos guardados (P=1000), 30 % de ruido"), salida / "ejemplos-guardados.png")
    nuevas = datos["x_test"][:8]
    ruidosas = patrones.invertir_bits(nuevas, 0.3, 12)
    salidas = {m: ex.responder(m, memorias, ruidosas, params)[0] for m in ex.MODELOS}
    guardar_fig(gr.ejemplos(nuevas, ruidosas, salidas, "Dígitos NUEVOS (nunca guardados), 30 % de ruido"), salida / "ejemplos-nuevos.png")


def cmd_consolidacion(a, datos, salida):
    tablas = []
    for s in lista(a.semillas, int):
        print(f"consolidacion: semilla {s}", flush=True)
        tablas.append(
            ex.consolidacion(datos, lista(a.cargas_consolidacion, int), repeticiones=a.repeticiones,
                             epocas=max(3, a.epocas // 2), consultas=a.consultas, semilla=s)
        )
    df = pl.concat(tablas)
    df.write_csv(salida / "consolidacion.csv")
    res = df.group_by(["modelo", "p"], maintain_order=True).agg(pl.col("exactitud").mean(), pl.col("recuerdos_distintos_repetidos").mean())
    guardar_fig(gr.consolidacion(res), salida / "consolidacion.png")
    print(res)


def cmd_tiempos(a, salida):
    cargas = (1000, 10000) if a.rapido else (1000, 10000, 60000)
    consultas = (1000,) if a.rapido else (1000, 10000)
    t = ex.tiempos(cargas, consultas)
    destino = salida / f"tiempos-{ml.dispositivo().split(':')[0]}.csv"
    t.write_csv(destino)
    guardar_fig(gr.tiempos(t), destino.with_suffix(".png"))
    print(t)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("comando", choices=["todo", "entrenar", "capacidad", "generalizacion", "consolidacion", "tiempos", "ejemplos"])
    ap.add_argument("--rapido", action="store_true", help="tamaños chicos para probar localmente")
    ap.add_argument("--salida", default=None)
    ap.add_argument("--epocas", type=int)
    ap.add_argument("--capas", default="784,512,256,32", help="entrada,ocultas...,código")
    ap.add_argument("--cargas")
    ap.add_argument("--ruidos")
    ap.add_argument("--semillas")
    ap.add_argument("--consultas", type=int)
    ap.add_argument("--cargas-consolidacion", dest="cargas_consolidacion")
    ap.add_argument("--repeticiones", type=int)
    ap.add_argument("--motor", default="jax", choices=["jax", "numpy"])
    a = ap.parse_args()
    for k, v in (RAPIDO if a.rapido else COMPLETO).items():
        if getattr(a, k) is None:
            setattr(a, k, v)

    salida = Path(a.salida or ("results/ml-rapido" if a.rapido else "results/ml"))
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "config.json").write_text(json.dumps({**vars(a), "dispositivo": ml.dispositivo()}, indent=2, ensure_ascii=False))
    print(f"dispositivo: {ml.dispositivo()} · salida: {salida}")

    if a.comando == "tiempos":
        return cmd_tiempos(a, salida)
    datos = patrones.mnist_dividido()
    if a.comando == "consolidacion":
        return cmd_consolidacion(a, datos, salida)
    params = obtener_params(a, datos, salida)
    if a.comando in ("capacidad", "todo"):
        cmd_barrido("capacidad", ex.capacidad, a, datos, params, salida)
    if a.comando in ("generalizacion", "todo"):
        cmd_barrido("generalizacion", ex.generalizacion, a, datos, params, salida)
    if a.comando in ("ejemplos", "todo"):
        cmd_ejemplos(datos, params, salida)
    if a.comando == "todo":
        cmd_consolidacion(a, datos, salida)
        cmd_tiempos(a, salida)


if __name__ == "__main__":
    main()
