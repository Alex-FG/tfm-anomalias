"""Pruebas de las funciones de la revision 2 con datos sinteticos (no son experimentos)."""
import numpy as np
import pytest

from tfm.config import cargar_yaml
from tfm.ejecucion import elegir_configuraciones
from tfm.experimento import Serie, escalar, evaluar_configuracion, especificaciones, preparar_copias
from tfm.metricas import evaluar_eventos
from tfm.revision2 import (analizar_alertas, ap_por_serie, configuraciones_revision, deriva, deteccion_y_fondo,
                           elegir_con, evaluar_con_etiquetados, modificar_spec, separacion_muestras)

CFG = cargar_yaml("protocolo.yaml")


def serie_sintetica(n=2400, semilla=0):
    r = np.random.default_rng(semilla)
    t = np.arange(n)
    x = (np.sin(2 * np.pi * t / 48) + 0.15 * r.normal(size=n)).reshape(-1, 1)
    k1, k2 = int(n * 0.3), int(n * 0.5)
    return Serie(0, "NAB", "sintetica", x, np.zeros(n, dtype=int), (0, k1), (k1, k2), (k2, n), 32, 288, [])


# ---------------------------------------------------------------- E3
def test_separacion_cero_une_solo_contiguas():
    assert separacion_muestras(0, 64) == 1
    assert separacion_muestras(0.5, 64) == 32
    assert separacion_muestras(2, 32) == 64


def test_agrupamiento_y_coherencia_con_el_protocolo():
    n, w = 2000, 32
    alerta = np.zeros(n, dtype=bool)
    alerta[100:110] = True            # evento falso de 10 muestras
    alerta[130:135] = True            # a 20 muestras del anterior: se une con separacion w, no con 0
    alerta[900:1300] = True           # evento falso largo, 400 muestras
    alerta[1500:1505] = True          # dentro de la ventana de la anomalia real
    eventos = [{"ini": 1490, "fin": 1495, "ref": 1490}]
    filas = {f["factor"]: f for f in analizar_alertas(alerta, eventos, w, 288, [0, 1], 5.0, 240.0)}
    assert filas[0]["n_fa"] == 3 and filas[1]["n_fa"] == 2
    prot = evaluar_eventos(alerta, eventos, w, 288)
    assert filas[1]["n_fa"] == prot["n_fa"]                    # con separacion w_eval coincide con el protocolo
    assert filas[1]["fraccion_falsa_alerta"] == pytest.approx(prot["alertas_muestra"])
    # el evento largo dura 400 muestras de 5 minutos: 2000 min, 1 + floor(2000 / 240) = 9 notificaciones
    assert max(filas[1]["duraciones_min"]) == pytest.approx(2000.0)
    assert filas[1]["notificaciones_dia"] * (n / 288) == pytest.approx(9 + 1 + 0)   # 9 + evento corto unido (35 muestras)


# ---------------------------------------------------------------- E2
def _resultado(serie, valores):
    filas = [{"metodo": m, "config": i, "params": {"w": i}, "ap": [v, v]} for (m, i), v in valores.items()]
    return {"serie": serie, "filas": filas}


def test_eleccion_con_todas_las_series_coincide_con_el_protocolo():
    res = [_resultado("a", {("knn", 0): 0.5, ("knn", 1): 0.6}), _resultado("b", {("knn", 0): 0.7, ("knn", 1): 0.4})]
    prot, _ = elegir_configuraciones(res)
    por = {r["serie"]: ap_por_serie(r) for r in res}
    mio = elegir_con(por, ["a", "b"])
    assert mio["knn"]["config"] == prot["knn"]["config"] == 0
    assert elegir_con(por, ["a"])["knn"]["config"] == 1            # con otra particion la eleccion cambia


# ---------------------------------------------------------------- E4
def test_configuraciones_de_la_comprobacion():
    confs = configuraciones_revision({"k": 5, "w": 64}, [16, 32, 64], {"k": [1, 3]})
    ps = [c["params"] for c in confs]
    assert {"k": 5, "w": 64} in ps and {"k": 5, "w": 16} in ps and {"k": 1, "w": 64} in ps
    assert len(ps) == len({tuple(sorted(p.items())) for p in ps}) == 5


def test_el_etiquetado_con_margen_reproduce_la_seleccion():
    s = serie_sintetica()
    xs = escalar(s)
    specs = especificaciones(s, xs, CFG, s.va, 123, 2)
    copias = preparar_copias(xs, specs, s.w_eval)
    params = {"k": 5, "w": 16}
    original = evaluar_configuracion(s, xs, "knn", params, copias, CFG, 1)
    nuevo = evaluar_con_etiquetados(s, xs, "knn", params, copias, CFG, 1)
    assert np.allclose(original["ap"], nuevo["ap_con_margen"], equal_nan=True)
    assert len(nuevo["ap_sin_margen"]) == len(copias)


# ---------------------------------------------------------------- E5
def test_modificar_spec_conserva_la_posicion():
    deg = {"tipo": "degradacion_gradual", "subtipo": None, "t_ini": 500, "t_fin": 589, "longitud": 90, "rampa": 60,
           "amplitud": 6.0, "metricas": [0], "signo": [1.0], "sigma_loc": [1.0], "t_imp": {}}
    m = modificar_spec(deg, 0.5, 1.0)
    assert m["amplitud"] == 3.0 and m["t_ini"] == 500 and m["t_imp"]["4"] is None and m["t_imp"]["3"] is not None
    d = modificar_spec(deg, 1.0, 0.5)
    assert d["rampa"] == 30 and d["longitud"] == 45 and d["t_fin"] == 544
    cong = {"tipo": "fallo_sostenido", "subtipo": "congelada", "t_ini": 10, "t_fin": 109, "longitud": 100,
            "amplitud": 0.0, "metricas": [0], "signo": [1.0], "sigma_loc": [1.0], "t_imp": None}
    assert modificar_spec(cong, 2.0, 1.0)["amplitud"] == 0.0
    assert modificar_spec(cong, 1.0, 0.5)["longitud"] == 50
    pico = {"tipo": "pico_abrupto", "subtipo": None, "t_ini": 10, "t_fin": 11, "longitud": 2, "amplitud": 5.0,
            "metricas": [0], "signo": [1.0], "sigma_loc": [1.0], "t_imp": None}
    p = modificar_spec(pico, 2.0, 0.5)
    assert p["amplitud"] == 10.0 and p["longitud"] == 2


# ---------------------------------------------------------------- E8
def test_deriva_detecta_un_cambio_de_nivel():
    s = serie_sintetica()
    xs = escalar(s)
    sin = deriva(xs, s.va, s.te)
    x2 = xs.copy()
    x2[s.te[0]:] += 5.0
    con = deriva(x2, s.va, s.te)
    assert sin["fuera"] < 0.05 and con["fuera"] > 0.9 and con["desplazamiento"] > sin["desplazamiento"]


# ---------------------------------------------------------------- E9
def test_deteccion_y_fondo_compara_la_misma_ventana():
    alerta = np.zeros(100, dtype=bool)
    alerta[30] = True
    specs = [{"tipo": "pico_abrupto", "subtipo": None, "t_ini": 525}, {"tipo": "pico_abrupto", "subtipo": None, "t_ini": 560}]
    copias = [np.array([0.0, 0.0, 2.0] + [0.0] * 7), np.zeros(10)]
    r = deteccion_y_fondo(alerta, 500, specs, copias, 1.0)
    assert r[0] == {"tipo": "pico_abrupto", "subtipo": None, "detectada": True, "t": 2, "fondo": True}
    assert r[1]["detectada"] is False and r[1]["fondo"] is False
    with pytest.raises(ValueError):
        deteccion_y_fondo(alerta, 500, [{"tipo": "x", "subtipo": None, "t_ini": 595}], [np.zeros(10)], 1.0)
