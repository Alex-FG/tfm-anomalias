"""Pruebas de la seleccion y de la ejecucion con una serie sintetica (no son experimentos)."""
import numpy as np

from tfm.config import cargar_yaml
from tfm.ejecucion import ejecutar_serie, elegir_configuraciones, seleccion_serie
from tfm.experimento import Serie

CFG = cargar_yaml("protocolo.yaml")


def serie_sintetica(n=3000, semilla=0):
    r = np.random.default_rng(semilla)
    t = np.arange(n)
    x = (np.sin(2 * np.pi * t / 48) + 0.15 * r.normal(size=n)).reshape(-1, 1)
    k1, k2 = int(n * 0.3), int(n * 0.5)
    return Serie(0, "NAB", "sintetica", x, np.zeros(n, dtype=int), (0, k1), (k1, k2), (k2, n), 64, 288, [])


def test_seleccion_devuelve_una_fila_por_configuracion():
    r = seleccion_serie(serie_sintetica(), CFG, ["pca", "knn", "linea_base"])
    n = {m: sum(f["metodo"] == m for f in r["filas"]) for m in ("pca", "knn", "linea_base")}
    assert n == {"pca": 12, "knn": 12, "linea_base": 1}
    assert r["n_copias"] > 0 and all(len(f["ap"]) == r["n_copias"] for f in r["filas"])


def test_seleccion_es_reproducible():
    a = seleccion_serie(serie_sintetica(), CFG, ["pca"])
    b = seleccion_serie(serie_sintetica(), CFG, ["pca"])
    assert [f["ap"] for f in a["filas"]] == [f["ap"] for f in b["filas"]]


def test_la_seleccion_no_depende_de_la_prueba():
    """Cambiar por completo el tramo de prueba no altera ninguna puntuacion de la seleccion."""
    s1 = serie_sintetica()
    s2 = serie_sintetica()
    s2.x[s2.te[0]:] = np.random.default_rng(3).normal(size=(len(s2.x) - s2.te[0], 1)) * 50
    a = seleccion_serie(s1, CFG, ["pca", "linea_base"])
    b = seleccion_serie(s2, CFG, ["pca", "linea_base"])
    assert [f["ap"] for f in a["filas"]] == [f["ap"] for f in b["filas"]]


def test_elegir_configuraciones_promedia_por_serie_y_gana_el_menor_indice_en_empate():
    def res(aps):
        return {"filas": [{"metodo": "m", "config": i, "params": {"w": i}, "ap": a} for i, a in enumerate(aps)]}
    mejores, tabla = elegir_configuraciones([res([[0.2, 0.4], [0.5, 0.5], [0.5, 0.5]]), res([[0.1], [0.3], [0.3]])])
    assert mejores["m"]["config"] == 1 and mejores["m"]["n_series"] == 2
    assert abs(mejores["m"]["ap_medio"] - (0.5 + 0.3) / 2) < 1e-12 and len(tabla) == 3


def test_ejecutar_serie_guarda_puntuaciones_umbral_y_copias():
    s = serie_sintetica()
    elegidas = {"isolation_forest": {"params": {"n_estimators": 100, "max_samples": 128, "w": 16}},
                "pca": {"params": {"varianza_retenida": 0.9, "w": 16}}}
    r = ejecutar_serie(s, CFG, elegidas, ["isolation_forest", "pca", "linea_base"], inyectar=True)
    assert len(r["specs"]) == 60
    claves = sorted(r["metodos"])
    assert sum(k.startswith("isolation_forest") for k in claves) == 5         # 5 repeticiones
    assert sum(k.startswith("pca") for k in claves) == 1 and sum(k.startswith("linea_base") for k in claves) == 1
    for v in r["metodos"].values():
        assert len(v["s_test"]) == s.te[1] - s.te[0] and np.isfinite(v["tau"]) and v["tau_5_por_dia"] <= v["tau"]
        assert len(v["s_copias"]) == 60
    sin = ejecutar_serie(s, CFG, elegidas, ["pca"], inyectar=False)
    assert sin["specs"] == [] and sin["metodos"]["pca|11"]["s_copias"] == []


def test_el_umbral_no_depende_de_la_prueba():
    s1, s2 = serie_sintetica(), serie_sintetica()
    s2.x[s2.te[0]:] += 100.0
    elegidas = {"pca": {"params": {"varianza_retenida": 0.9, "w": 16}}}
    a = ejecutar_serie(s1, CFG, elegidas, ["pca"], inyectar=False)["metodos"]["pca|11"]["tau"]
    b = ejecutar_serie(s2, CFG, elegidas, ["pca"], inyectar=False)["metodos"]["pca|11"]["tau"]
    assert a == b
