# Machine learning: hipocampo + corteza

Esta parte amplía la propuesta original. La red de Hopfield clásica sigue siendo la base;
aquí se agrega un modelo que **aprende de datos** y una memoria que **escala a decenas de
miles de recuerdos**, todo en JAX para que corra en GPU si el nodo la tiene.

## La idea

Inspirada en el modelo de memoria de Spens y Burgess (*Nature Human Behaviour*, 2024):

| Pieza | En el cerebro | En el código |
|---|---|---|
| **Hipocampo** | guarda episodios concretos tras verlos una vez | Hopfield moderna (`hopfield_moderno.py`) |
| **Corteza** | aprende representaciones generales con la experiencia | autoencoder que limpia ruido (`ml.py`) |
| **Consolidación** | el hipocampo "repite" recuerdos (por ejemplo al dormir) y la corteza aprende de ellos | `experimentos_ml.consolidacion` |

Es un modelo de juguete: no reproduce la memoria humana ni la conciencia.

## Los modelos

- **Hopfield clásica:** la de 1982 sobre píxeles, regla de Hebb. Referencia.
- **Hopfield moderna:** guarda los dígitos tal cual y recupera con
  `estado ← softmax(β · estado · Mᵀ) · M` (Ramsauer et al., 2020). Es la misma cuenta que la
  atención de un transformer. Con β grande se queda con el recuerdo más parecido. Son solo
  multiplicaciones de matrices: por eso aprovecha la GPU.
- **Autoencoder:** red 784 → 512 → 256 → **32** → 256 → 512 → 784. Se entrena con los
  60 000 dígitos de MNIST, dándole imágenes con píxeles invertidos y pidiéndole la limpia
  (pérdida: entropía cruzada; optimizador: Adam).
- **Autoencoder + Hopfield moderna:** el autoencoder resume cada dígito en 32 números, la
  memoria moderna recuerda en ese espacio aprendido y el decodificador redibuja.

## Los experimentos

| Experimento | Pregunta | Métrica principal |
|---|---|---|
| `capacidad` | ¿cuántos recuerdos guardados se recuperan con ruido? (P hasta 60 000) | `identificado`: ganó justo el recuerdo dañado |
| `generalizacion` | con dígitos que **nunca** vio, ¿reconoce qué número es? | `misma_clase`: el recuerdo ganador es del mismo dígito |
| `consolidacion` | ¿una corteza que solo ve repeticiones del hipocampo aprende? | exactitud por píxel en dígitos nuevos |
| `tiempos` | NumPy contra JAX (CPU o GPU) | consultas por segundo |

`exactitud` siempre es la fracción de píxeles iguales al dígito limpio.

## Cómo correrlo

```bash
python scripts/ml.py todo --rapido         # local, ~1 min en CPU
python scripts/ml.py todo                  # completo
python scripts/ml.py capacidad --cargas 10,1000,60000 --semillas 0-4
python scripts/ml.py tiempos               # mide en el dispositivo que haya
```

En Kabré (ver también `docs/hpc.md`):

```bash
bash hpc/preparar.sh                        # CPU
GPU=1 bash hpc/preparar.sh                  # con JAX para CUDA 12, si hay nodos con GPU
PARTICION=<cpu> bash hpc/lanzar.sh ml
PARTICION=<gpu> bash hpc/lanzar.sh ml-gpu
PARTICION=<gpu> ML_ARGS="tiempos" bash hpc/lanzar.sh ml-gpu   # solo la comparación de velocidad
```

Los resultados quedan en `results/ml-cpu/` y `results/ml-gpu/`: CSV, figuras, los pesos del
autoencoder (`autoencoder.npz`) y `config.json` con los parámetros y el dispositivo usados.
Comparar `tiempos-cpu.csv` con `tiempos-gpu.csv` da la aceleración por GPU.

## Advertencias para interpretar

- Con β grande, la Hopfield moderna de un paso se comporta como "buscar el recuerdo más
  parecido". Eso explica su enorme capacidad y hay que decirlo así.
- La clásica falla con MNIST aun con pocos dígitos porque los dígitos se parecen entre sí;
  con patrones aleatorios aguanta unos 0,14 × N.
- El autoencoder nunca redibuja un píxel perfecto: su `exactitud` tiene un techo, aunque
  identifique bien el recuerdo.
- La GPU solo se nota con P y cantidad de consultas grandes; con tamaños chicos el costo de
  copiar datos domina.
- JAX en GPU necesita el driver NVIDIA del nodo. Si `jax.devices()` no muestra la GPU en el
  log, el trabajo corrió en CPU.
