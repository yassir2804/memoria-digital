"""Descarga MNIST (un archivo .npz de unos 11 MB) en data/.

    uv run python scripts/descargar_mnist.py
"""

import urllib.request

from memoria.patrones import RUTA_MNIST

URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"


def main():
    if RUTA_MNIST.exists():
        print(f"Ya existe: {RUTA_MNIST}")
        return
    RUTA_MNIST.parent.mkdir(exist_ok=True)
    parcial = RUTA_MNIST.with_suffix(".parcial")
    urllib.request.urlretrieve(URL, parcial)
    parcial.rename(RUTA_MNIST)
    print(f"Guardado en {RUTA_MNIST}")


if __name__ == "__main__":
    main()
