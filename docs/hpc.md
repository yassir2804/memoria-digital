# Correr en Kabré (Slurm)

Idea: primero se prueba todo en chico, local; después se manda lo grande al cluster con
parámetros. Los resultados salen en CSV por tarea, sin que las tareas se esperen entre sí.

## Paso 1 · una vez, en el nodo de login

```bash
git clone https://github.com/yassir2804/memoria-digital && cd memoria-digital
bash hpc/preparar.sh          # crea .venv (con uv si existe, si no venv + pip)
```
Si el cluster exige módulos de Python: `MODULOS="<nombre>" bash hpc/preparar.sh`
(ver `module avail`).

## Paso 2 · prueba local, sin Slurm (también sirve en tu laptop)

```bash
bash hpc/prueba_local.sh      # tests + barrido de 2 tareas + unir + escalado 1 y 2 hilos
```
Si termina con `OK`, el código y el entorno andan.

## Paso 3 · prueba de Slurm, diminuta

```bash
PARTICION=<partición> bash hpc/lanzar.sh prueba
squeue -u $USER ; ls logs/
```
Confirma que la partición, el entorno y los logs funcionan. `SOLO_MOSTRAR=1` imprime el
`sbatch` sin enviarlo.

## Paso 4 · exprimir el cluster

```bash
# barrido grande: un job array, una tarea por (semilla, P)
PARTICION=<partición> SEMILLAS=0-19 CPUS=8 SIMULTANEAS=40 bash hpc/lanzar.sh completo
DATOS=mnist REGLA=pinv bash hpc/lanzar.sh completo

# escalado en hilos de un nodo (1,2,4,... hilos)
PARTICION=<partición> CPUS=16 bash hpc/lanzar.sh escalado
```
Al terminar: `python scripts/unir_resultados.py results/barrido-aleatorios-hebb`
(escribe `todo.csv`, `resumen.csv` y las figuras en esa carpeta).

## Dos formas de usar muchos cores

| Qué | Cómo | Para qué sirve |
|---|---|---|
| Muchas tareas independientes | job array (`--array`) | más semillas y más combinaciones de P |
| Hilos dentro de una tarea | `--cpus-per-task` → `NUMBA_NUM_THREADS` | más consultas por segundo en una tarea |

`escalado` mide la segunda: tiempo vs. hilos y aceleración para el reporte de HPC.
Para comparar con justicia, la compilación de Numba queda fuera del tiempo medido.

## Pendiente de ajustar con el material de la escuela

Estos archivos no fijan partición, cuenta ni módulos porque no los conozco de Kabré;
se pasan por variable. Revisa en el README del curso: nombre de la partición, si hace
falta `--account`, y si hay módulos de Python. Los `#SBATCH` por defecto
(`--time`, `--cpus-per-task`) se pueden cambiar al lanzar con `TIEMPO` y `CPUS`.
GPU: la parte de machine learning (JAX) sí corre en GPU: `GPU=1 bash hpc/preparar.sh` y
`bash hpc/lanzar.sh ml-gpu` (pide `--gres=gpu:1`; el formato exacto depende de Kabré, se
cambia con `GPUS=`). Ver `docs/ml.md`. La red clásica (Numba) sigue siendo solo CPU.
