# Teoría: redes de Hopfield

Léanla juntos, con papel. Cada sección corresponde a un ejercicio de [`TALLER.md`](../TALLER.md).

## 1. La red

Son $N$ neuronas. Cada una vale $s_i \in \{-1,+1\}$. Todas se conectan con todas
mediante pesos $W_{ij}$, con $W_{ij}=W_{ji}$ (simétrica) y $W_{ii}=0$.

Una imagen de 28×28 es un estado de $N = 784$ neuronas.

## 2. Memorizar: la regla de Hebb

Para guardar $P$ patrones $\xi^1,\dots,\xi^P$:

$$W_{ij} = \frac{1}{N}\sum_{\mu=1}^{P}\xi^\mu_i\,\xi^\mu_j \quad (i\neq j)$$

Si dos neuronas suelen valer lo mismo, su peso es positivo; si suelen ser
opuestas, negativo. No hay entrenamiento por gradiente: se calcula una sola vez.

### Ejemplo a mano (4 neuronas)

Guardamos $\xi = (+1,+1,-1,-1)$. Entonces $W_{ij} = \xi_i\xi_j/4$:

$$W=\frac14\begin{pmatrix}0&1&-1&-1\\1&0&-1&-1\\-1&-1&0&1\\-1&-1&1&0\end{pmatrix}$$

## 3. Recordar

Cada neurona calcula su **campo local** y toma su signo:

$$h_i=\sum_j W_{ij}s_j, \qquad s_i \leftarrow \operatorname{signo}(h_i)$$

Si $h_i = 0$, no cambia.

Entrada dañada: $s=(+1,-1,-1,-1)$ (se volteó la neurona 2).

$$h_2=\tfrac14\big[(1)(1)+(-1)(-1)+(-1)(-1)\big]=\tfrac34>0 \;\Rightarrow\; s_2=+1$$

La red recuperó $\xi$.

## 4. La energía: por qué siempre termina

$$E(s) = -\tfrac12\sum_{i,j}W_{ij}s_is_j$$

Al actualizar solo la neurona $i$ (con $W$ simétrica y diagonal cero):

$$\Delta E = -\,(s_i^{nuevo}-s_i)\,h_i$$

Si la neurona cambia, $s_i^{nuevo}$ tiene el signo de $h_i$, así que
$\Delta E = -2|h_i| < 0$. La energía baja en cada cambio y solo hay $2^N$ estados:
la red **tiene que detenerse** en un mínimo.

En el ejemplo, $E$ pasa de $0$ (dañada) a $-1.5$ (recuperada).

**Para pensar:** si actualizan todas a la vez (síncrono), este argumento ya no
sirve. Prueben con 2 neuronas, $W_{12}>0$ y $s=(+1,-1)$.

## 5. Capacidad: cuántos patrones caben

Supongan que $s=\xi^1$ y que los patrones son aleatorios. Separando el patrón 1
del resto:

$$h_i\,\xi^1_i \approx \underbrace{1}_{\text{señal}} + \underbrace{\frac1N\sum_{\mu\neq1}\sum_{j\neq i}\xi^1_i\xi^\mu_i\xi^\mu_j\xi^1_j}_{\text{ruido (interferencia)}}$$

El ruido es una suma de muchos $\pm1$ al azar: se parece a una normal de media 0
y varianza $\alpha = P/N$ (la **carga**). Un bit queda mal si el ruido es menor que $-1$:

$$\Pr(\text{error}) \approx \tfrac12\,\operatorname{erfc}\!\left(\sqrt{\frac{N}{2P}}\right)$$

| $\alpha$ | error en el primer paso |
|---|---|
| 0.05 | 0.0004 % |
| 0.138 | 0.36 % |
| 0.25 | 2.3 % |

Un error inicial pequeño puede provocar otros en cadena. El análisis completo
(Amit, Gutfreund y Sompolinsky, 1985) dice que la memoria colapsa en
$\alpha_c \approx 0.138$. Para $N=784$ son unos **108 patrones**.

## 6. Cuando los patrones se parecen

La cuenta anterior exige patrones independientes. Los dígitos de MNIST comparten
casi todo el fondo, la interferencia no se cancela y con 5 dígitos Hebb ya falla.

La regla de la **pseudoinversa**, $W = X^{+}X$ (cada fila de $X$ es un patrón),
proyecta sobre el espacio de los patrones y los hace estables aunque se parezcan.
A cambio necesita todos los patrones a la vez.

## 7. Estados que nadie guardó

- El inverso $-\xi$ de cada patrón también es un mínimo. Con más de 50 % de ruido se llega a él.
- Aparecen mezclas de patrones (estados espurios).
