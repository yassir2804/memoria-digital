# Guía del equipo

## El modelo en cinco líneas

- N neuronas con estado -1 o +1 (en una imagen 28 x 28, N = 784).
- Memorizar: `W = Xᵀ X / N`, con la diagonal en cero (regla de Hebb).
- Recordar: cada neurona toma el signo de `h_i = Σ_j W_ij s_j`, una a la vez.
- La energía `E = -½ sᵀ W s` nunca sube, así que la red se detiene en un mínimo.
- Con patrones aleatorios, la memoria funciona hasta P ≈ 0.138 N.

## Métricas

- **Exactitud:** fracción de bits iguales al patrón original (0.5 es azar).
- **Éxito:** exactitud ≥ 0.99.
- **Carga:** P / N.
- **Aceleración:** tiempo de NumPy / tiempo del motor.

## Reparto sugerido

1. Modelo y pruebas (`hopfield.py`, `tests/`).
2. Datos: MNIST, ruido, entradas incompletas (`patrones.py`).
3. Experimentos y gráficos (`experimentos.py`, `graficos.py`).
4. Interpretación y presentación (notebook y esta guía).

## Limitaciones que hay que decir

- No es un modelo de la memoria humana ni de la conciencia.
- Los dígitos de MNIST comparten mucho fondo: con la regla de Hebb se mezclan
  con muy pocos patrones. La capacidad 0.138 N es solo para bits independientes.
- La pseudoinversa ayuda con patrones parecidos, pero no es una regla local.
- Binarizar con un umbral pierde los grises.
- Con ruido mayor al 50 % la red converge al patrón invertido.
- Solo se midió CPU; no hay comparación con GPU.
- Los tiempos dependen del equipo y no incluyen la compilación de Numba.

## Presentación (5 diapositivas)

1. Pregunta. 2. Cómo funciona la red, con una imagen recuperada.
3. Exactitud contra ruido y contra carga. 4. Tiempos NumPy y Numba.
5. Limitaciones y qué haríamos después.
