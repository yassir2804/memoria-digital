# Prompt para continuar en la sesión local

Copiá todo lo que está debajo de la línea y pegalo como primer mensaje en la sesión local.

---

Hola. Vengo de una sesión en la nube donde trabajamos en mi proyecto del hackatón y quiero
seguir aquí. Te dejo todo el contexto.

## Cómo quiero trabajar

- Respondeme en español.
- Estoy aprendiendo: explicame antes de hacer, en lenguaje sencillo (ni muy técnico ni
  infantil), y andá paso a paso.
- **No te pongas como autor ni como coautor** en commits ni PRs. Los commits van con mi
  nombre (Yassir Jiménez Carballo) y sin línea `Co-Authored-By`. Revisá `git config user.name`
  antes del primer commit.
- No subas fotos médicas ni datos al repo: `data/` y `results/` están en `.gitignore`.
- Sé honesto con los resultados: si algo no se probó o no se midió, decilo.

## El proyecto

- Repo privado: `yassir2804/memoria-digital`. Colaboradora: Sofía Lizano Alfaro (SofL22).
- Hackatón de la Costa Rica HPC School 2026: "Memoria digital: simulación de memoria
  asociativa en redes de Hopfield". La propuesta está en `docs/propuesta.pdf`.
- Pregunta: ¿cómo afectan la cantidad de recuerdos guardados y el ruido a la capacidad de
  una red de Hopfield para recuperar información?
- Todo tiene que correr en el cluster **Kabré** (Slurm), primero con una prueba local y
  después a escala.

## Ramas (todas en el mismo commit `fee26b8` al cerrar la sesión en la nube)

- `main`: el proyecto completo.
- `derm1m-local`: **la rama para trabajar ahora** (imágenes médicas).
- `imagenes-medicas` y `main-rohlc4`: copias de `main`; se pueden ignorar.
- El taller guiado que había hecho (ejercicios con huecos) se quitó de `main`. Si alguna vez
  hace falta, está en el commit `4bd5aa4`.

Primero: `git fetch && git checkout derm1m-local && git pull`.

## Qué hay en el código

| Archivo | Qué hace |
|---|---|
| `src/memoria/hopfield.py` | Hopfield clásica (regla de Hebb y pseudoinversa); motores NumPy, Numba y Numba paralelo |
| `src/memoria/patrones.py` | patrones aleatorios, letras, MNIST (incluye `mnist_dividido()` con entrenamiento/prueba), ruido |
| `src/memoria/hopfield_moderno.py` | Hopfield moderna: `softmax(β · q · Mᵀ) · M`; motores NumPy y JAX (CPU o GPU) |
| `src/memoria/ml.py` | autoencoder que limpia ruido (784→512→256→32), entrenado con JAX + Optax |
| `src/memoria/experimentos_ml.py` | experimentos de capacidad, generalización, consolidación y tiempos |
| `scripts/ml.py` | corre todo el ML con parámetros (`todo --rapido` para probar) |
| `scripts/suenos.py` | figura de los "sueños" de la memoria |
| `scripts/barrido.py`, `escalado.py`, `unir_resultados.py` | barrido de la red clásica partido en tareas de un job array, y escalado en hilos |
| `hpc/` | `preparar.sh` (entorno; `GPU=1` para JAX con CUDA 12), `prueba_local.sh`, `lanzar.sh` (modos `prueba`, `completo`, `escalado`, `ml`, `ml-gpu`), los `.sbatch` |
| `docs/hpc.md`, `docs/ml.md`, `docs/imagenes_medicas.md` | guías y el plan de imágenes médicas |
| `resultados/ml-nube-cpu/` | figuras y tablas de la corrida en la nube |

Dependencias: `uv sync --python 3.12 --extra ml` (CPU) o `--extra gpu`. Las partición,
cuenta y módulos de Kabré no están fijos en los scripts: se pasan como variables
(`PARTICION`, `CUENTA`, `MODULOS`, `CPUS`, `TIEMPO`, `GPUS`).

## Resultados de hoy (nube, CPU de 4 núcleos, sin GPU; MNIST completo, 3 semillas)

**Autoencoder:** 30 épocas de ~3 s. Con dígitos nuevos y 30 % de ruido reconstruye el 94 %
de los píxeles.

**Capacidad** (recuerdos guardados, 20 % de ruido, % que identifica el recuerdo exacto):

| P | Clásica | Moderna (píxeles) | Autoencoder + moderna | Solo autoencoder |
|---|---|---|---|---|
| 10 | 13 % | 100 % | 100 % | 100 % |
| 100 | 1 % | 100 % | 99,7 % | 97,7 % |
| 1 000 | 0 % | 99,8 % | 93 % | 89 % |
| 10 000 | — | 99,1 % | 79 % | 71 % |
| 60 000 | — | 97,4 % | 62 % | 51 % |

La clásica falla con MNIST aun con 10 dígitos (los dígitos se parecen) y responde siempre
la misma mancha (recuerdo falso). Con el autoencoder, la "misma clase" sigue alta (97 % con
60 000) aunque el recuerdo exacto baje: el espacio aprendido junta dígitos parecidos.

**Generalización** (dígitos nuevos, 20 % de ruido, % que acierta el número):

| P | Clásica | Moderna | Autoencoder + moderna | Solo autoencoder |
|---|---|---|---|---|
| 10 | 12 % | 32 % | 36 % | 34 % |
| 100 | 12 % | 61 % | 70 % | 67 % |
| 1 000 | 12 % | 82 % | 86 % | 83 % |
| 10 000 | — | 89 % | 91 % | 88 % |
| 60 000 | — | 92,5 % | 91,6 % | 90 % |

El espacio aprendido ayuda con pocos recuerdos; con muchos, los píxeles alcanzan.

**Consolidación** (inspirada en Spens y Burgess 2024: Hopfield = hipocampo, autoencoder =
corteza). La corteza entrenada solo con 30 000 "sueños" del hipocampo (entradas de ruido
que caen en un recuerdo) llega casi a la referencia entrenada con datos reales: con
P = 10 000, 94,7 % contra 95,2 % de píxeles en dígitos nuevos.

**Sueños:** con β = 1 casi todos son copias exactas (algunas mezclas); con β = 0,02 todos
son el mismo promedio borroso. Casi no sueña con el 1 (2 % de los sueños con P = 1000;
hipótesis sin comprobar: trazos finos, "hoyo" más chico).

**Tiempos** (Hopfield moderna, CPU): JAX entre 7 y 18 veces más rápido que NumPy. Con
60 000 recuerdos y 10 000 consultas: NumPy 114 s, JAX 8 s. **Falta medir en Kabré y en GPU.**

## Lo que quiero hacer ahora: imágenes médicas (Derm1M en Kabré)

Ya tengo la base de datos en Kabré: `/data/yjimenez/derm1m` (en el repo, `data` es un
enlace a esa carpeta), con `Derm1M_v2_pretrain.csv` (descripciones) y `reddit.zip` (fotos de
Reddit; no bajé el resto). También tengo DermLIP / PanDerm funcionando en Kabré (prueba del
3 de noviembre: 18 imágenes, 13/18 con ViT-B-16 y 15/18 con PanDerm).

Plan (detalle en `docs/imagenes_medicas.md`):

```
fotos de Derm1M → DermLIP/PanDerm (GPU de Kabré) → códigos .npy → Hopfield moderna → mismos experimentos
```

1. Ver las columnas del CSV y cuántas fotos hay:
   `head -3 data/Derm1M_v2_pretrain.csv` y `unzip -l data/reddit.zip | tail -3`.
2. `scripts/codificar_imagenes.py`: pasar las fotos por DermLIP (reusando el código de mi
   prueba del 3 de noviembre) y guardar `codigos.npy` + `ids.csv` (+ etiqueta si hay).
   Daños realistas para las consultas: tapar una parte, recortar, desenfocar.
3. Generalizar `experimentos_ml.py` para que acepte cualquier conjunto de códigos y
   etiquetas (MNIST queda como prueba).
4. `hpc/codificar_gpu.sbatch` para codificar en GPU.
5. Correr capacidad, daño, sueños y tiempos CPU/GPU con Derm1M.

**Advertencias:**
- DermLIP se entrenó con Derm1M: sirve para estudiar la **memoria** (guardar, recuperar,
  daño, velocidad), **no** para afirmar que diagnostica bien. Para casos nuevos hace falta
  PAD-UFES-20 o HAM10000 (en mi tarea de RADIO propuse PAD-UFES-20, sin confirmar con el equipo).
- Revisar la licencia de Derm1M antes de mostrar fotos. Nada es una herramienta clínica.

## Otras cosas que quiero probar (en orden de prioridad)

1. Correr en Kabré lo que ya existe: `bash hpc/prueba_local.sh`, luego
   `PARTICION=<...> bash hpc/lanzar.sh ml` y `ml-gpu`, y el barrido y escalado de la red
   clásica. Comparar `tiempos-cpu.csv` contra `tiempos-gpu.csv`.
2. Barrer β intermedios en los sueños para ver si "inventa" dígitos nuevos (imaginación).
3. Idea LeJEPA (Balestriero y LeCun, 2025, arXiv 2511.08544): embeddings repartidos como
   gaussiana isotrópica (regularizador SIGReg). Hipótesis sin probar: reducen la interferencia
   entre recuerdos y suben la capacidad de la memoria en el espacio aprendido.

## Pendientes

- El commit `e584f65` (seteo de Slurm) tiene a "Claude" como autor. Arreglarlo exige
  reescribir el historial de `main` con push forzado: no lo hagas sin preguntarme.
- Decidir si se queda la regla de la pseudoinversa (no estaba en la propuesta).
- Confirmar que Sofía aceptó la invitación al repo.

Empezá preguntándome si ya estoy en Kabré y mostrame cómo revisar el CSV y el zip.
