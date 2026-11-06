"""Pruebas de la orquestacion con una serie sintetica (no son experimentos)."""
import numpy as np
import pytest

from tfm.config import cargar_yaml
from tfm.detectores import crear
from tfm.experimento import (Serie, ajustar, escalar, evaluar_configuracion, especificaciones,
                             preparar_copias, puntuar_rango, puntuar_segmento, umbral)

CFG = cargar_yaml("protocolo.yaml")


def serie_sintetica(n=2400, semilla=0):
    r = np.random.default_rng(semilla)
    t = np.arange(n)
    x = (np.sin(2 * np.pi * t / 48) + 0.15 * r.normal(size=n)).reshape(-1, 1)
    k1, k2 = int(n * 0.3), int(n * 0.5)
    return Serie(0, "NAB", "sintetica", x, np.zeros(n, dtype=int), (0, k1), (k1, k2), (k2, n), 32, 288, [])


def test_el_escalado_solo_usa_el_entrenamiento():
    s = serie_sintetica()
    a = escalar(s)
    s2 = serie_sintetica()
    s2.x[s2.va[0]:] += 1000.0                       # cambiar validacion y prueba
    b = escalar(s2)
    assert np.array_equal(a[:s.va[0]], b[:s.va[0]])


@pytest.mark.parametrize("metodo,params", [
    ("isolation_forest", {"n_estimators": 100, "max_samples": 128, "w": 16}),
    ("knn", {"k": 10, "w": 16}),
    ("pca", {"varianza_retenida": 0.9, "w": 16}),
    ("linea_base", {}),
])
def test_las_puntuaciones_son_causales(metodo, params):
    """La puntuacion en t no cambia si se alteran los datos posteriores a t (nivel de pipeline)."""
    s = serie_sintetica()
    xs = escalar(s)
    w = params.get("w", 1)
    det = crear(metodo, params, CFG, 1)
    ajustar(det, xs, w, s.tr)
    a, b = s.te
    base = puntuar_rango(det, xs, w, a, b)
    for t in (a + 100, a + 500, b - 300):
        x2 = xs.copy()
        x2[t + 1:] = np.random.default_rng(5).normal(size=(len(x2) - t - 1, 1)) * 10
        otra = puntuar_rango(det, x2, w, a, b)
        assert np.allclose(otra[: t - a + 1], base[: t - a + 1], equal_nan=True)


def test_umbral_es_el_cuantil_del_presupuesto():
    s = np.arange(1000, dtype=float)
    assert umbral(s, np.zeros(1000, dtype=bool), 100) == pytest.approx(np.quantile(s, 0.99))
    excl = np.zeros(1000, dtype=bool)
    excl[900:] = True
    assert umbral(s, excl, 100) == pytest.approx(np.quantile(s[:900], 0.99))


def test_puntuar_segmento_coincide_con_puntuar_el_rango_completo_cuando_no_hay_anomalia():
    s = serie_sintetica()
    xs = escalar(s)
    det = crear("isolation_forest", {"n_estimators": 100, "max_samples": 128}, CFG, 1)
    ajustar(det, xs, 16, s.tr)
    a, b = s.va
    completo = puntuar_rango(det, xs, 16, a, b)
    lo, hi, desde = a + 100, a + 150, a + 100 - 32
    parcial = puntuar_segmento(det, xs[desde:hi + 1], desde, 16, lo, hi)
    assert np.allclose(parcial, completo[lo - a: hi - a + 1])


def test_evaluar_configuracion_detecta_anomalias_inyectadas():
    s = serie_sintetica()
    xs = escalar(s)
    specs = especificaciones(s, xs, CFG, s.va, semilla=99, n_copias=3)
    assert len(specs) >= 6
    copias = preparar_copias(xs, specs, s.w_eval)
    r = evaluar_configuracion(s, xs, "extended_isolation_forest", {"ndim": 2, "ntrees": 100, "w": 16}, copias, CFG, 1)
    assert len(r["ap"]) == len(copias) and np.nanmean(r["ap"]) > 0.3
    assert np.isfinite(r["tau"]) and r["t_ajuste"] > 0
    base = evaluar_configuracion(s, xs, "linea_base", {}, copias, CFG)
    assert np.nanmean(base["ap"]) > 0.2
