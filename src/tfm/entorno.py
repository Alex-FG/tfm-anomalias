"""Configuracion del entorno de ejecucion: hilos y registro de versiones.

`fijar_un_hilo` debe llamarse antes de importar numpy, scikit-learn o TensorFlow,
porque esas librerias leen las variables al cargarse. La medicion de coste del
protocolo exige un unico hilo de CPU.
"""
import os
import platform
import sys

VARIABLES_HILOS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def fijar_un_hilo() -> None:
    for nombre in VARIABLES_HILOS:
        os.environ[nombre] = "1"
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")   # todo en CPU


def versiones() -> dict:
    """Versiones de Python y de las librerias que intervienen en los resultados."""
    from importlib import metadata

    paquetes = ["numpy", "pandas", "scipy", "scikit-learn", "pyod", "isotree",
                "tensorflow-cpu", "keras", "vus", "statsmodels", "scikit-posthocs"]
    salida = {"python": sys.version.split()[0], "sistema": platform.platform()}
    for p in paquetes:
        try:
            salida[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            salida[p] = None
    return salida
