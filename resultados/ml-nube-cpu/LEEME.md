# Resultados del 11 de diciembre (nube, CPU de 4 núcleos, sin GPU)

Generados con `python scripts/ml.py todo` (configuración en `config.json`) y
`python scripts/suenos.py`. No son los números de HPC: los de Kabré van en otra carpeta.
Los CSV grandes por consulta y los pesos del autoencoder no se suben; se regeneran.

| Archivo | Qué muestra |
|---|---|
| `capacidad-*.png`, `capacidad-resumen.csv` | recuerdos guardados y dañados: ¿se recupera el exacto? |
| `generalizacion-*.png`, `generalizacion-resumen.csv` | dígitos nuevos: ¿reconoce qué número es? |
| `consolidacion.png`, `consolidacion.csv` | la "corteza" aprende de los sueños del "hipocampo" |
| `tiempos-cpu.png`, `tiempos-cpu.csv` | Hopfield moderna: NumPy vs JAX en CPU |
| `ejemplos-*.png` | lo que responde cada modelo a dígitos dañados |
| `suenos-*.png` | los sueños: copias, mezclas y el efecto de beta |
| `entrenamiento.*` | pérdida del autoencoder por época |
