"""Los \"sueños\" de la memoria moderna: entradas de puro ruido que caen en un recuerdo.

Fila por configuración (P recuerdos, beta). Verde = copia exacta de un recuerdo, rojo = mezcla.

    python scripts/suenos.py results/ml
"""
import sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from memoria import patrones, hopfield_moderno as hm

salida = sys.argv[1] if len(sys.argv) > 1 else "results/ml"
d = patrones.mnist_dividido()
rng = np.random.default_rng(0)
orden = rng.permutation(60000)

fig, ejes = plt.subplots(6, 12, figsize=(12, 6.6))
resumen = []
for fila0, (p, beta) in enumerate([(10, 1.0), (1000, 1.0), (1000, 0.02)]):
    mem, etq = d["x_train"][orden[:p]], d["y_train"][orden[:p]]
    ruido = rng.choice(np.array([-1, 1], np.int8), size=(3000, 784))
    fin, gan = hm.recuperar(mem, ruido, beta=beta, pasos=3)
    suenos = np.where(fin >= 0, 1, -1).astype(np.int8)
    copia = (suenos == mem[gan]).all(axis=1)
    resumen.append((p, beta, copia.mean(), np.bincount(etq[gan], minlength=10) / len(gan), len(np.unique(gan))))
    for k in range(24):
        ax = ejes[2 * fila0 + k // 12, k % 12]
        ax.imshow(suenos[k].reshape(28, 28), cmap="gray_r", vmin=-1, vmax=1)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#2ca02c" if copia[k] else "#d62728"); s.set_linewidth(2)
        ax.set_title(f"{etq[gan[k]]}{'' if copia[k] else ' mezcla'}", fontsize=7)
    ejes[2 * fila0, 0].set_ylabel(f"P={p}\nβ={beta}", rotation=0, ha="right", va="center", fontsize=9)
fig.suptitle("Sueños de la memoria: verde = copia exacta de un recuerdo, rojo = mezcla\n(número arriba = recuerdo que más pesó)", fontsize=10)
fig.tight_layout(); fig.savefig(f"{salida}/suenos-muestra.png", dpi=130)

fig, ax = plt.subplots(figsize=(7, 3.5))
ancho = 0.27
for i, (p, beta, frac, dist, n) in enumerate(resumen):
    ax.bar(np.arange(10) + (i - 1) * ancho, dist, ancho, label=f"P={p}, β={beta}: {frac:.0%} copias, {n} recuerdos visitados")
ax.axhline(0.1, color="k", ls="--", lw=0.8)
ax.set_xticks(range(10)); ax.set_xlabel("número soñado"); ax.set_ylabel("fracción de sueños")
ax.set_title("¿Con qué números sueña? (línea = reparto parejo)"); ax.legend(fontsize=7); fig.tight_layout()
fig.savefig(f"{salida}/suenos-numeros.png", dpi=130)
for r in resumen: print(r[0], r[1], f"copias={r[2]:.2f}", f"visitados={r[4]}", np.round(r[3], 2))
