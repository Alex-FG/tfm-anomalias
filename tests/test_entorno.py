import os

from tfm.entorno import VARIABLES_HILOS, fijar_un_hilo, versiones


def test_fijar_un_hilo():
    fijar_un_hilo()
    assert all(os.environ[v] == "1" for v in VARIABLES_HILOS)


def test_librerias_clave_instaladas():
    v = versiones()
    assert v["python"].startswith("3.11")
    for p in ("numpy", "scikit-learn", "pyod", "isotree", "vus"):
        assert v[p] is not None, f"falta {p}"
