"""Pruebas del generador de anomalias y del clasificador con series sinteticas."""
import numpy as np
import pytest

from tfm.anomalias import aplicar, generar_especificaciones, sigma_local, tiempo_de_impacto
from tfm.clasificacion import clasificar_segmento
from tfm.config import cargar_yaml

CFG = cargar_yaml("protocolo.yaml")
WE = 32
RNG = np.random.default_rng(7)
X = RNG.normal(size=2000)
ETQ = np.zeros(2000, dtype=int)
ETQ[1500:1520] = 1
REGION = (1000, 2000)


def especs(tipo, x=X, etq=ETQ, region=REGION, semilla=1, n=20):
    return generar_especificaciones(x, etq, region, tipo, CFG, WE, semilla, serie_id=3, n_copias=n)


@pytest.mark.parametrize("tipo", ["pico_abrupto", "degradacion_gradual", "fallo_sostenido"])
def test_20_copias_dentro_de_la_region_y_con_separacion(tipo):
    e = especs(tipo)
    assert len(e) == 20
    for s in e:
        assert REGION[0] <= s["t_ini"] and s["t_fin"] <= REGION[1] - WE - 1
        assert s["t_fin"] < 1500 - WE or s["t_ini"] > 1519 + WE          # separacion de la anomalia real
        assert s["t_ini"] >= 2 * WE


def test_reproducible_con_la_misma_semilla_y_distinto_con_otra():
    assert especs("pico_abrupto") == especs("pico_abrupto")
    assert especs("pico_abrupto", semilla=2) != especs("pico_abrupto")


def test_parametros_de_la_tabla_9():
    for s in especs("pico_abrupto"):
        assert 1 <= s["longitud"] <= 3 and 4 <= s["amplitud"] <= 8
    for s in especs("degradacion_gradual"):
        assert 30 <= s["rampa"] <= 120 and s["longitud"] == s["rampa"] + s["rampa"] // 2
        assert 5 <= s["amplitud"] <= 8
    for s in especs("fallo_sostenido"):
        assert 30 <= s["longitud"] <= 240


def test_fallo_sostenido_mitad_cambio_de_nivel_y_mitad_congelada():
    sub = [s["subtipo"] for s in especs("fallo_sostenido")]
    assert sub.count("cambio_nivel") == 10 and sub.count("congelada") == 10


def test_aplicar_modifica_solo_el_segmento():
    for tipo in ("pico_abrupto", "degradacion_gradual", "fallo_sostenido"):
        for s in especs(tipo, n=4):
            y = aplicar(X, s)
            fuera = np.ones(len(X), dtype=bool)
            fuera[s["t_ini"]: s["t_fin"] + 1] = False
            assert np.array_equal(y[fuera], X[fuera])


def test_pico_tiene_la_amplitud_en_sigma_loc():
    s = especs("pico_abrupto", n=1)[0]
    y = aplicar(X, s)
    sg = sigma_local(X, s["t_ini"], WE)[0]
    dif = (y - X)[s["t_ini"]]
    assert abs(abs(dif) - s["amplitud"] * sg) < 1e-9


def test_metrica_congelada_repite_el_ultimo_valor_previo():
    s = [s for s in especs("fallo_sostenido") if s["subtipo"] == "congelada"][0]
    y = aplicar(X, s)
    assert np.all(y[s["t_ini"]: s["t_fin"] + 1] == X[s["t_ini"] - 1])


def test_degradacion_alcanza_el_impacto_y_crece_hasta_la_meseta():
    for s in especs("degradacion_gradual", n=5):
        d = (aplicar(X, s) - X)[s["t_ini"]: s["t_fin"] + 1] * s["signo"][0] / s["sigma_loc"][0]
        assert abs(d.max() - s["amplitud"]) < 1e-9 and np.all(np.diff(d) >= -1e-12)
        for nivel in ("3", "4", "5"):
            t = s["t_imp"][nivel]
            assert d[t - s["t_ini"]] >= float(nivel) - 1e-9 and (t == s["t_ini"] or d[t - s["t_ini"] - 1] < float(nivel))
        assert s["t_imp"]["3"] <= s["t_imp"]["4"] <= s["t_imp"]["5"]


def test_tiempo_de_impacto_formula():
    assert tiempo_de_impacto(8.0, 40, 100, 4.0) == 100 + 19          # 8 * (k + 1) / 40 >= 4 -> k = 19


def test_multivariante_afecta_entre_una_y_tres_metricas():
    Xm = RNG.normal(size=(2000, 10))
    Xm[:, 4] = 1.0                                   # metrica constante: no se elige
    e = generar_especificaciones(Xm, ETQ, REGION, "pico_abrupto", CFG, WE, 1, 0)
    assert all(1 <= len(s["metricas"]) <= 3 and 4 not in s["metricas"] for s in e)
    y = aplicar(Xm, e[0])
    cambiadas = np.flatnonzero((y != Xm).any(axis=0)).tolist()
    assert cambiadas == e[0]["metricas"]


def test_no_hay_inyeccion_si_no_cabe_la_duracion_minima():
    etq = np.zeros(2000, dtype=int)
    etq[1000:2000:40] = 1                            # etiquetas tan densas que no queda hueco
    assert especs("fallo_sostenido", etq=etq) == []


def test_se_vuelve_a_sortear_la_duracion_si_no_cabe():
    etq = np.zeros(2000, dtype=int)
    etq[1190] = 1                                    # deja un hueco libre de unas 100 muestras antes
    etq[1300:] = 1
    e = especs("fallo_sostenido", etq=etq, region=(1000, 1250), n=6)
    assert len(e) == 6 and all(s["t_fin"] < 1190 - WE or s["t_ini"] > 1190 + WE for s in e)


# ---------------------------------------------------------------- clasificador
def serie_con(forma, L, base=None):
    r = np.random.default_rng(1)
    x = r.normal(size=600)
    a = 300
    if forma == "pico":
        x[a: a + L] += 8
    elif forma == "nivel":
        x[a: a + L] += 8
    elif forma == "rampa":
        x[a: a + L] += np.linspace(0, 10, L)
        x[a + L:] += 0
    elif forma == "congelada":
        x[a: a + L] = x[a - 1]
    return x, a, a + L - 1


@pytest.mark.parametrize("forma,L,tipo,subtipo", [
    ("pico", 3, "pico_abrupto", None),
    ("nivel", 60, "fallo_sostenido", "abrupto"),
    ("congelada", 60, "fallo_sostenido", "congelada"),
    ("rampa", 80, "degradacion_gradual", None),
])
def test_clasificador_reconoce_las_formas_basicas(forma, L, tipo, subtipo):
    x, a, b = serie_con(forma, L)
    r = clasificar_segmento(x, a, b, CFG)
    assert r["tipo"] == tipo and r.get("subtipo") == subtipo


def test_clasificador_segmento_de_duracion_intermedia_no_es_clasificable():
    x, a, b = serie_con("nivel", 10)
    assert clasificar_segmento(x, a, b, CFG)["tipo"] == "no_clasificable"


def test_clasificador_sin_contexto_suficiente():
    x = np.random.default_rng(0).normal(size=200)
    assert clasificar_segmento(x, 20, 25, CFG)["motivo"] == "contexto_insuficiente"


def test_el_clasificador_reconoce_las_anomalias_que_inyecta_el_generador():
    """Sobre ruido normal: picos y fallos se reconocen casi siempre; las degradaciones solo en
    parte, porque con el ruido el instante t50 cae a menudo por debajo de 0,3 L (ver D18)."""
    minimos = {"pico_abrupto": 0.9, "fallo_sostenido": 0.9, "degradacion_gradual": 0.4}
    for tipo, minimo in minimos.items():
        aciertos = total = 0
        for sem in range(3):
            for s in especs(tipo, n=10, semilla=sem):
                r = clasificar_segmento(aplicar(X, s), s["t_ini"], s["t_fin"], CFG)
                aciertos += r["tipo"] == tipo
                total += 1
        assert aciertos / total >= minimo, (tipo, aciertos, total)
