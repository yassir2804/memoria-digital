# Taller guiado: memoria digital

Para dos personas, cada una en su computadora. La meta es **entender**, no terminar rápido.

Regla del taller: antes de ejecutar algo, digan en voz alta qué esperan que pase.

> La versión completa está en `src/memoria/` y en `taller/soluciones/`.
> No la abran hasta haber intentado cada ejercicio.

## 0. Preparación (cada quien)

```bash
git clone https://github.com/yassir2804/memoria-digital.git   # si ya lo tienen: git pull
cd memoria-digital
uv sync --python 3.12
uv run pytest            # la referencia: debe pasar
uv run pytest taller     # sus ejercicios: deben FALLAR al inicio
```

En VS Code, para los cuadernos elijan el kernel de `.venv`.

## Qué usamos del curso

| Tecnología | Unidad de la escuela | Dónde la usan | Qué aprenden |
|---|---|---|---|
| NumPy | repaso `numpy-refresher` | ej1 a ej3 | pensar en matrices en vez de bucles |
| Numba | `01-cpu-numba`, `02-cpu-threads` | ej4 | compilación, `prange`, qué se puede paralelizar |
| GPU | `03-gpu-concepts` | ej5 | por qué las multiplicaciones de matrices vuelan |
| JAX | `04-jax-basics` | ej5 | `jit`, `lax.scan`, medir con `block_until_ready` |
| Polars | `polars-pyarrow` | bloque 7 | agrupar y resumir resultados |
| Visualización | `07-visualization`, `ipywidgets` | laboratorio | contar una idea por gráfico |
| Slurm en Kabré | sesiones de Kabré | bloque 8 | particiones, job arrays, escalado |

No usamos Dask, MPI, RAPIDS ni Optuna: este problema no los necesita.

## Plan

Cada ejercicio lo escribe una persona (**conductora**) mientras la otra pregunta.
Después, quien escribió lo explica. A y B son quienes ustedes decidan.

| # | Tema | Archivo en `taller/` | Escribe | Tiempo |
|---|---|---|---|---|
| 1 | Pesos y energía | `ej1_pesos.py` | A | 25 min |
| 2 | Recordar | `ej2_recordar.py` | B | 25 min |
| 3 | Ruido y métrica | `ej3_ruido.py` | A | 15 min |
| 4 | Hiperparámetros | `laboratorio.ipynb` | juntos | 30 min |
| 5 | Numba | `ej4_numba.py` | B | 25 min |
| 6 | JAX y GPU | `ej5_jax.py` | juntos | 30 min |
| 7 | Resultados | `notebooks/memoria_digital.ipynb` | juntos | 20 min |
| 8 | Kabré | `hpc/` | juntos | 30 min |

Si hay poco tiempo: **1, 2, 4 y 7**.

### 1. Pesos y energía

Lean [teoría](docs/teoria.md) 1, 2 y 4. Antes de programar, calculen **a mano** `W`
guardando `(+1,+1,-1,-1)` y `(+1,-1,+1,-1)`. ¿Qué pesos quedan en cero? ¿Por qué?

```bash
uv run pytest taller -k ej1
```

### 2. Recordar

Teoría 3. Con su `W` a mano, recuperen `(+1,+1,+1,-1)`.

```bash
uv run pytest taller -k ej2
```

Preguntas: ¿por qué se copia la entrada? ¿Qué pasa si `max_barridos=1`?

### 3. Ruido y métrica

```bash
uv run pytest taller -k ej3
```

Pregunta: ¿por qué 0.5 de exactitud significa "no recordó nada"?

### 4. Hiperparámetros (laboratorio interactivo)

Abran `taller/laboratorio.ipynb`, **Run All** y llenen su tabla.

| Hiperparámetro | Qué es | Pregunta |
|---|---|---|
| `otros` (P) | patrones guardados | ¿con cuántos deja de recordar la letra? Comparen con 0.138 × 784 |
| `ruido` | fracción de bits volteados | ¿qué pasa con 0.8? (teoría 7) |
| `regla` | `hebb` o `pinv` | ¿cuál aguanta más y por qué? |
| `barridos` | máximo de iteraciones | ¿cuántos hacen falta en realidad? |
| `semilla` | azar | ¿cambia la conclusión o solo el detalle? |

Piensen también: el **umbral de éxito** (0.99 en `experimentos.py`) lo elegimos
nosotros. ¿Cómo cambian las conclusiones con 0.95?

### 5. Numba

```bash
uv run pytest taller -k ej4
```

Preguntas: ¿por qué se paraleliza sobre las entradas y no sobre las neuronas?
¿Por qué la primera llamada tarda más?

### 6. JAX y GPU

Teoría 4, "Para pensar".

```bash
uv run pytest taller -k ej5
uv run python scripts/comparar_gpu.py
```

Preguntas: ¿cuál es más rápido y para qué tamaños? ¿Es una comparación justa?
(Un motor es asíncrono y el otro síncrono.)

### 7. Resultados

Abran el notebook principal. Para cada gráfico escriban **una frase** con lo que muestra.

Miren MNIST con Hebb: la exactitud casi no cambia con el ruido. ¿Qué está
devolviendo la red? Grafiquen un estado final para comprobarlo.

### 8. Kabré

Guía: [`docs/hpc.md`](docs/hpc.md).

```bash
git pull
MODULOS="uv/0.11.14" bash hpc/preparar.sh
MODULOS="uv/0.11.14" bash hpc/prueba_local.sh
PARTICION=kura bash hpc/lanzar.sh prueba
SBATCH_HINT=nomultithread PARTICION=kura CPUS=20 bash hpc/lanzar.sh escalado
mkdir -p logs && sbatch hpc/gpu.sbatch          # CPU contra GPU
squeue -u $USER
```

Preguntas: ¿la aceleración crece igual que el número de hilos? ¿Por qué no?

## Cómo trabajar los dos sin chocar

Cada quien edita **solo su archivo**. Al terminar un ejercicio:

```bash
git add taller/ej1_pesos.py
git commit -m "ej1: regla de Hebb y energia"
git pull --rebase
git push
```

No suban las salidas del laboratorio los dos a la vez: que lo haga una persona.

## Limitaciones y mejoras (para la presentación)

| Limitación | Mejora posible |
|---|---|
| Capacidad ≈ 0.138 N | pseudoinversa; redes de Hopfield modernas |
| Patrones parecidos se mezclan | pseudoinversa, centrar los patrones |
| Binarizar pierde grises | neuronas continuas |
| W ocupa N² | pesos dispersos |
| El síncrono puede oscilar | asíncrono por bloques |
| No modela la memoria humana | decirlo claramente |

## Autoevaluación

Cada quien debe poder explicar sin mirar:

1. Cómo se construye `W` y qué significa un peso negativo.
2. Por qué la red siempre se detiene.
3. Por qué se llena la memoria.
4. Qué parte se puede paralelizar y cuál no.
5. Una limitación y cómo la mejorarían.
