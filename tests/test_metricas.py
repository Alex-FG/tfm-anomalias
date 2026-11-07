"""Pruebas de las metricas con casos que se calculan a mano."""
import numpy as np
import pytest

from tfm.metricas import agrupar_alertas, evaluar_eventos, evaluar_resultado, metricas_ranking


def test_agrupar_alertas_une_las_separadas_por_w_eval_o_menos():
    assert agrupar_alertas([10, 11, 12, 20, 40], 8) == [(10, 20), (40, 40)]
    assert agrupar_alertas([], 8) == []
    assert agrupar_alertas([5], 8) == [(5, 5)]


def test_evaluar_eventos_caso_calculado_a_mano():
    n = 1000
    alerta = np.zeros(n, dtype=bool)
    alerta[[105, 106, 107, 300, 700, 701]] = True
    eventos = [{"ini": 100, "fin": 110, "ref": 100}, {"ini": 500, "fin": 520, "ref": 505}]
    r = evaluar_eventos(alerta, eventos, w_eval=10, m_d=100)           # 10 dias de prueba
    assert r["n_eventos"] == 2 and r["n_detectados"] == 1 and r["t_det"] == [105, None]
    assert r["recall_ev"] == 0.5 and r["n_alertas_evento"] == 3
    assert r["precision_ev"] == pytest.approx(1 / 3) and r["n_fa"] == 2
    assert r["fa_dia"] == pytest.approx(0.2) and r["alertas_muestra"] == pytest.approx(3 / 1000)
    assert r["f1_ev"] == pytest.approx(2 * (1 / 3) * 0.5 / (1 / 3 + 0.5))


def test_alerta_tardia_dentro_del_margen_posterior_cuenta_como_deteccion_y_no_como_falsa():
    alerta = np.zeros(300, dtype=bool)
    alerta[118] = True                                                   # ventana [100, 120 + 0 + 10] = hasta 130
    r = evaluar_eventos(alerta, [{"ini": 100, "fin": 120, "ref": 100}], 10, 100)
    assert r["n_detectados"] == 1 and r["n_fa"] == 0


def test_serie_sin_eventos_solo_cuenta_falsas_alertas():
    alerta = np.zeros(200, dtype=bool)
    alerta[50] = True
    r = evaluar_eventos(alerta, [], 10, 100)
    assert np.isnan(r["recall_ev"]) and r["n_fa"] == 1 and r["fa_dia"] == pytest.approx(0.5) and r["precision_ev"] == 0.0


def test_metricas_ranking_puntuacion_perfecta_y_casos_no_calculables():
    y = np.zeros(300, dtype=int)
    y[100:110] = 1
    s = y + np.random.default_rng(0).random(300) * 0.1
    m = metricas_ranking(s, y, 16)
    assert m["auc_roc"] == pytest.approx(1.0) and m["auc_pr"] == pytest.approx(1.0) and 0.5 < m["vus_pr"] <= 1.0
    assert np.isnan(metricas_ranking(s, np.zeros(300, dtype=int), 16)["auc_pr"])


def _corrida(metodo, tau, s_test, s_copias, semilla=11):
    return {"metodo": metodo, "semilla": semilla, "params": {}, "tau": tau, "tau_5_por_dia": tau / 2,
            "s_test": np.asarray(s_test, dtype=np.float32), "s_copias": s_copias, "t_ajuste": 0.0}


def test_latencia_y_anticipacion_respecto_a_la_linea_base():
    n = 400
    metodo = np.zeros(n)
    metodo[101] = 5.0                                                    # alerta en 101
    base = np.zeros(n)
    base[108] = 5.0                                                      # la linea base avisa en 108
    ev = [{"ini": 100, "fin": 120, "ref": 105}]                          # punto etiquetado en 105 (como NAB)
    r = {"conjunto": "NAB", "serie": "x", "id": 0, "w_eval": 10, "m_d": 288, "specs": [],
         "metodos": {"linea_base|11": _corrida("linea_base", 1.0, base, []), "m|11": _corrida("m", 1.0, metodo, [])}}
    _, filas_ev, _ = evaluar_resultado(r, np.zeros(n, dtype=int), ev, con_vus=False)
    fm = [f for f in filas_ev if f["metodo"] == "m"][0]
    assert fm["t_det"] == 101 and fm["lat"] == -4 and fm["a_lb"] == 7      # negativa: avisa antes del punto etiquetado
    fb = [f for f in filas_ev if f["metodo"] == "linea_base"][0]
    assert fb["lat"] == 3 and np.isnan(fb["a_lb"])


def test_anomalias_inyectadas_latencia_anticipacion_y_impacto():
    spec = {"tipo": "degradacion_gradual", "subtipo": None, "t_ini": 100, "t_fin": 190, "longitud": 91,
            "t_imp": {"3": 130, "4": 140, "5": 150}}
    s_m = np.zeros(100)
    s_m[20] = 9.0                                                        # alerta en 100 + 20 = 120
    s_b = np.zeros(100)
    s_b[35] = 9.0                                                        # linea base en 135
    r = {"conjunto": "NAB", "serie": "x", "id": 0, "w_eval": 10, "m_d": 288, "specs": [spec],
         "metodos": {"linea_base|11": _corrida("linea_base", 1.0, np.zeros(50), [s_b]),
                     "m|11": _corrida("m", 1.0, np.zeros(50), [s_m])}}
    _, _, sint = evaluar_resultado(r, np.zeros(50, dtype=int), [], con_vus=False)
    f = [x for x in sint if x["metodo"] == "m"][0]
    assert f["detectada"] and f["lat"] == 20 and f["a_lb"] == 15
    assert f["a_imp_3"] == 10 and f["a_imp_4"] == 20 and f["a_imp_5"] == 30
    b = [x for x in sint if x["metodo"] == "linea_base"][0]
    assert b["lat"] == 35 and np.isnan(b["a_lb"]) and b["a_imp_4"] == 5
    assert f["detectada_5"]                                              # tau5 = tau / 2 tambien dispara


def test_la_anomalia_no_detectada_no_tiene_latencia():
    spec = {"tipo": "pico_abrupto", "subtipo": None, "t_ini": 100, "t_fin": 101, "longitud": 2, "t_imp": None}
    r = {"conjunto": "NAB", "serie": "x", "id": 0, "w_eval": 10, "m_d": 288, "specs": [spec],
         "metodos": {"linea_base|11": _corrida("linea_base", 1.0, np.zeros(50), [np.zeros(20)])}}
    _, _, sint = evaluar_resultado(r, np.zeros(50, dtype=int), [], con_vus=False)
    assert not sint[0]["detectada"] and np.isnan(sint[0]["lat"])
