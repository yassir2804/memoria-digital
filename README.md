# Memoria digital

Memoria asociativa en redes de Hopfield. Hackatón de investigación,
Costa Rica HPC School 2026. [Propuesta original](docs/propuesta.pdf).

**Pregunta:** ¿cómo afectan la cantidad de patrones almacenados y el nivel de
ruido a la capacidad de una red de Hopfield para recuperar información?

**¿Quieren aprender cómo funciona?** Empiecen por el [taller guiado](TALLER.md)
y la [teoría](docs/teoria.md).

## Arranque

```bash
uv sync --python 3.12 --extra ml
uv run pytest
uv run python scripts/descargar_mnist.py     # opcional, ~11 MB
uv run python scripts/correr_experimentos.py # CSV y figuras en results/
uv run python scripts/ml.py todo --rapido   # machine learning (requiere uv sync --extra ml)
uv run jupyter lab notebooks/memoria_digital.ipynb
```

En VS Code: abrir `memoria-digital.code-workspace` y elegir el intérprete
`.venv` como kernel del notebook.

## Estructura

| Archivo | Qué tiene |
|---|---|
| `src/memoria/hopfield.py` | pesos (Hebb y pseudoinversa) y recuperación: NumPy, Numba, Numba paralelo |
| `src/memoria/patrones.py` | aleatorios, letras, MNIST, ruido y entradas incompletas |
| `src/memoria/experimentos.py` | barridos de carga y ruido, tiempos, tablas de Polars |
| `src/memoria/graficos.py` | figuras |
| `src/memoria/hopfield_moderno.py` | Hopfield moderna (NumPy y JAX, CPU o GPU) |
| `src/memoria/ml.py` | autoencoder que limpia ruido, entrenado con JAX + Optax |
| `src/memoria/experimentos_ml.py` | capacidad, generalización, consolidación y tiempos |
| `scripts/ml.py` | corre los experimentos de ML con parámetros |
| `notebooks/memoria_digital.ipynb` | el recorrido completo |
| `docs/guia.md` | modelo, métricas, reparto de tareas y limitaciones |
| `docs/ml.md` | la parte de machine learning: hipocampo + corteza |
| `docs/hpc.md` | correr en Kabré con Slurm (CPU y GPU) |

## Cluster

Ver [`docs/hpc.md`](docs/hpc.md): prueba local, job arrays de Slurm y escalado en hilos.

## Equipo

Sofía Lizano Alfaro | Yassir Jimenéz Carballo 
