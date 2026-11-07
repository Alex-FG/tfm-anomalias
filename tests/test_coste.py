import time

import numpy as np

from tfm.config import cargar_yaml
from tfm.coste import PicoMemoria, medir_coste
from tfm.detectores import crear

CFG = cargar_yaml("protocolo.yaml")


def test_pico_de_memoria_detecta_una_reserva_grande():
    with PicoMemoria() as pm:
        x = np.ones(30_000_000)                      # unos 240 MB
        time.sleep(0.05)
        del x
    assert pm.mb > 150


def test_medir_coste_con_un_detector_real():
    W = np.random.default_rng(0).normal(size=(2000, 32))
    r = medir_coste(lambda: crear("pca", {"varianza_retenida": 0.9}, CFG), lambda d: d.ajustar(W),
                    lambda d: (d.puntuar(W), len(W))[1], repeticiones=3)
    assert r["t_entrenamiento_s"] > 0 and r["t_inferencia_ms_por_1000"] > 0
    assert 0 < r["tamano_modelo_mb"] < 1 and r["n_ventanas_inferencia"] == 2000


def test_el_tamano_del_modelo_crece_con_los_datos_de_kNN():
    r = np.random.default_rng(1)
    pequeno = medir_coste(lambda: crear("knn", {"k": 5}, CFG), lambda d: d.ajustar(r.normal(size=(500, 16))),
                          lambda d: (d.puntuar(r.normal(size=(50, 16))), 50)[1], repeticiones=2)
    grande = medir_coste(lambda: crear("knn", {"k": 5}, CFG), lambda d: d.ajustar(r.normal(size=(5000, 16))),
                         lambda d: (d.puntuar(r.normal(size=(50, 16))), 50)[1], repeticiones=2)
    assert grande["tamano_modelo_mb"] > 5 * pequeno["tamano_modelo_mb"]
