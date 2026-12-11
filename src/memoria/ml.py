"""Autoencoder que limpia ruido (denoising autoencoder), escrito en JAX y entrenado con Optax.

Es la parte de machine learning: la red APRENDE, a partir de miles de dígitos, a resumir
cada imagen de 784 píxeles en un código corto (por ejemplo 32 números) y a reconstruirla.
Durante el entrenamiento se le dan imágenes con píxeles invertidos al azar y se le pide la
imagen limpia, así aprende a quitar ruido.

En el proyecto cumple el papel de la "corteza": una representación aprendida que generaliza.
La memoria Hopfield moderna hace de "hipocampo": guarda recuerdos concretos.

JAX corre en la GPU si existe y en la CPU si no, sin cambiar este código.
"""

from time import perf_counter

import numpy as np


def dispositivo() -> str:
    import jax

    d = jax.devices()[0]
    return f"{d.platform}:{getattr(d, 'device_kind', d.platform)}"


def a01(x: np.ndarray) -> np.ndarray:
    """-1/+1 -> 0/1 (lo que entiende el autoencoder)."""
    return (np.asarray(x) > 0).astype(np.float32)


def a_pm1(p: np.ndarray) -> np.ndarray:
    """probabilidades 0..1 -> -1/+1."""
    return np.where(np.asarray(p) > 0.5, 1, -1).astype(np.int8)


def iniciar(semilla: int = 0, capas=(784, 512, 256, 32)) -> dict:
    """Pesos iniciales (He). capas = (entrada, ocultas..., código)."""
    rng = np.random.default_rng(semilla)

    def capa(a, b):
        return (rng.normal(0, np.sqrt(2 / a), (a, b)).astype(np.float32), np.zeros(b, np.float32))

    ida = [capa(a, b) for a, b in zip(capas[:-1], capas[1:])]
    vuelta = [capa(a, b) for a, b in zip(capas[::-1][:-1], capas[::-1][1:])]
    return {"cod": ida, "dec": vuelta}


def _red(capas, x):
    import jax

    for w, b in capas[:-1]:
        x = jax.nn.relu(x @ w + b)
    w, b = capas[-1]
    return x @ w + b


def codificar(params, x01):
    """(K, 784) en 0/1 -> códigos (K, d)."""
    return np.asarray(_red(params["cod"], np.asarray(x01, np.float32)))


def decodificar(params, z):
    """códigos (K, d) -> probabilidades de píxel encendido (K, 784)."""
    import jax

    return np.asarray(jax.nn.sigmoid(_red(params["dec"], np.asarray(z, np.float32))))


def reconstruir(params, x01):
    return decodificar(params, codificar(params, x01))


def entrenar(
    x01: np.ndarray,
    epocas: int = 10,
    lote: int = 256,
    ruido_max: float = 0.4,
    tasa: float = 1e-3,
    semilla: int = 0,
    capas=(784, 512, 256, 32),
    verbose: bool = True,
) -> tuple[dict, list[dict]]:
    """Entrena el autoencoder. Cada imagen recibe un nivel de ruido al azar en [0, ruido_max].

    Devuelve los pesos y un historial por época (pérdida y segundos). La primera época
    incluye la compilación de JAX; las demás miden solo el cálculo.
    """
    import jax
    import jax.numpy as jnp
    import optax

    params = jax.tree_util.tree_map(jnp.asarray, iniciar(semilla, capas))
    opt = optax.adam(tasa)
    estado = opt.init(params)
    datos = jnp.asarray(x01, jnp.float32)  # al dispositivo una sola vez
    n = (len(datos) // lote) * lote

    def perdida(p, ruidosa, limpia):
        logits = _red(p["dec"], _red(p["cod"], ruidosa))
        return optax.sigmoid_binary_cross_entropy(logits, limpia).mean()

    @jax.jit
    def paso(p, e, clave, limpia):
        k1, k2 = jax.random.split(clave)
        nivel = jax.random.uniform(k1, (limpia.shape[0], 1), maxval=ruido_max)
        voltear = jax.random.uniform(k2, limpia.shape) < nivel
        ruidosa = jnp.where(voltear, 1.0 - limpia, limpia)
        valor, grad = jax.value_and_grad(perdida)(p, ruidosa, limpia)
        cambios, e = opt.update(grad, e, p)
        return optax.apply_updates(p, cambios), e, valor

    clave = jax.random.PRNGKey(semilla)
    historial = []
    for epoca in range(epocas):
        t0 = perf_counter()
        clave, kperm = jax.random.split(clave)
        orden = jax.random.permutation(kperm, len(datos))[:n].reshape(-1, lote)
        total = 0.0
        for idx in orden:
            clave, k = jax.random.split(clave)
            params, estado, valor = paso(params, estado, k, datos[idx])
            total += valor
        total = float(total) / len(orden)  # sincroniza con el dispositivo
        historial.append({"epoca": epoca + 1, "perdida": total, "segundos": perf_counter() - t0})
        if verbose:
            print(f"  época {epoca + 1}/{epocas}: pérdida={total:.4f} ({historial[-1]['segundos']:.1f} s)", flush=True)
    return jax.tree_util.tree_map(np.asarray, params), historial


def guardar(params: dict, ruta) -> None:
    planos = {f"{lado}_{i}_{wb}": v for lado in ("cod", "dec") for i, par in enumerate(params[lado]) for wb, v in zip("wb", par)}
    np.savez(ruta, **planos)


def cargar(ruta) -> dict:
    with np.load(ruta) as d:
        salida = {}
        for lado in ("cod", "dec"):
            n = len([k for k in d.files if k.startswith(lado) and k.endswith("_w")])
            salida[lado] = [(d[f"{lado}_{i}_w"], d[f"{lado}_{i}_b"]) for i in range(n)]
        return salida
