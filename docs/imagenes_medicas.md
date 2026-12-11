# Rama `imagenes-medicas`: memoria asociativa con fotos de piel (Derm1M)

Objetivo: correr los mismos experimentos de memoria (capacidad, daño, sueños, velocidad en
GPU) con fotos dermatológicas reales en vez de dígitos de MNIST.

## Idea

```
fotos de Derm1M  →  DermLIP / PanDerm (preentrenado, GPU de Kabré)  →  códigos .npy
códigos          →  Hopfield moderna (hopfield_moderno.py)          →  experimentos de hoy
```

El autoencoder de MNIST no sirve para fotos reales: el codificador pasa a ser DermLIP, que
ya funciona en Kabré (prueba del 3 de noviembre).

## Datos

- Derm1M en Hugging Face: `redlessone/Derm1M`. En Kabré ya están
  `Derm1M_v2_pretrain.csv` y `reddit.zip` en `/data/yjimenez/derm1m`.
- **Las fotos y los códigos NO se suben al repo** (`data/` y `results/` están en `.gitignore`).
- Revisar la licencia y los términos de uso del dataset antes de mostrar fotos.

## Qué se puede afirmar y qué no

- DermLIP se entrenó con Derm1M. Sirve para estudiar **la memoria** (guardar y recuperar
  las mismas fotos, cuánto daño aguanta, velocidad), **no** para medir diagnóstico.
- Para medir generalización a casos nuevos hace falta un conjunto que DermLIP no vio:
  PAD-UFES-20 o HAM10000.
- Ningún resultado es una herramienta clínica.

## Pasos

1. [ ] Revisar en Kabré las columnas del CSV y cuántas fotos trae `reddit.zip`:
       `head -3 data/Derm1M_v2_pretrain.csv` y `unzip -l data/reddit.zip | tail -3`.
2. [ ] `scripts/codificar_imagenes.py`: pasar fotos por DermLIP (mismo código que la prueba
       del 3 de noviembre) y guardar `codigos.npy` + `ids.csv` (+ etiqueta si existe).
       Daños realistas para las consultas: tapar una parte, recortar, desenfocar.
3. [ ] Generalizar `experimentos_ml.py` para que acepte cualquier conjunto de códigos y
       etiquetas, no solo MNIST (MNIST se queda como prueba).
4. [ ] `hpc/codificar_gpu.sbatch`: codificación en GPU.
5. [ ] Correr capacidad, daño, sueños y tiempos CPU/GPU con Derm1M.
6. [ ] (Opcional) Repetir con PAD-UFES-20 para medir casos nuevos.
