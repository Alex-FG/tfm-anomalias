"""Pruebas del marco de seleccion con datos sinteticos construidos a mano."""
import numpy as np
import pandas as pd
import pytest

from tfm.marco import (GENERAL, METODOS, DatosConjunto, aplicar_regla, coste_por_metrica, dominados, estado_limites,
                       mejor_unico, particiones, perdida, resumir_validacion, significativos_frente_a, validar)

LIM = {"inferencia_ms_ventana": 1, "entrenamiento_s": 60, "modelo_mb": 5, "memoria_proceso_mb": 512}


def coste_base():
    c = pd.DataFrame({"inferencia_ms_ventana": 0.01, "entrenamiento_s": 1.0, "modelo_mb": 1.0, "memoria_proceso_mb": 10.0},
                     index=METODOS)
    c["inferencia_ms_ventana"] = np.linspace(0.01, 0.08, 8)
    return c


def datos(medias, n=30, ruido=0.0, ant=None, fa=None, coste=None):
    r = np.random.default_rng(0)
    series = [f"s{i:02d}" for i in range(n)]
    X = pd.DataFrame({m: medias[m] + ruido * r.standard_normal(n) for m in METODOS}, index=series)
    A = pd.DataFrame({m: (ant or {}).get(m, 0.0) for m in METODOS}, index=series)
    F = pd.DataFrame({m: (fa or {}).get(m, 1.0) for m in METODOS}, index=series)
    return DatosConjunto("X", {GENERAL: X}, {GENERAL: A}, F, coste if coste is not None else coste_base(), series)


def medias_con(**kw):
    return {m: kw.get(m, 0.1) for m in METODOS}


def test_coste_por_metrica_divide_salvo_memoria():
    c = pd.DataFrame([{"metodo": "knn", "n_metricas": 38, "t_inferencia_ms_por_1000": 380.0, "t_entrenamiento_s": 76.0,
                       "tamano_modelo_mb": 190.0, "memoria_entrenamiento_mb": 200.0, "memoria_inferencia_mb": 100.0}])
    r = coste_por_metrica(c).loc["knn"]
    assert r["inferencia_ms_ventana"] == pytest.approx(0.01)
    assert r["entrenamiento_s"] == pytest.approx(2.0)
    assert r["modelo_mb"] == pytest.approx(5.0)
    assert r["memoria_proceso_mb"] == pytest.approx(200.0)


def test_limites_y_factor():
    c = coste_base()
    c.loc["pca", "memoria_proceso_mb"] = 600.0
    assert not estado_limites(c, LIM).loc["pca", "cumple"]
    assert estado_limites(c, LIM, 2).loc["pca", "cumple"]
    assert estado_limites(c, LIM).loc["knn", "cumple"]


def test_recursos_limitados_descarta_al_mejor():
    c = coste_base()
    c.loc["pca", "memoria_proceso_mb"] = 600.0
    d = datos(medias_con(pca=0.9, knn=0.85), ruido=0.01, coste=c, ant={"pca": 5.0})
    assert aplicar_regla(d, GENERAL, "sin_restriccion", d.series, LIM)["recomendado"] == "pca"
    r = aplicar_regla(d, GENERAL, "limitados", d.series, LIM)
    assert r["recomendado"] == "knn" and "pca" not in r["factibles"]


def test_diferencia_significativa_y_grande_excluye():
    # el resto queda entre ambos: un par de rangos contiguos no alcanzaria la diferencia critica de Nemenyi
    m = {x: 0.7 for x in METODOS} | {"pca": 0.9, "knn": 0.5}
    d = datos(m, ruido=0.01, ant={"knn": 100.0})
    r = aplicar_regla(d, GENERAL, "sin_restriccion", d.series, LIM)
    assert r["recomendado"] == "pca" and "knn" not in r["equivalentes"]


def test_margen_hace_equivalente_y_desempata_por_anticipacion():
    m = {x: 0.485 for x in METODOS} | {"pca": 0.50, "knn": 0.47}
    d = datos(m, ruido=0.001, ant={"knn": 10.0})
    r = aplicar_regla(d, GENERAL, "sin_restriccion", d.series, LIM)
    assert r["mejor"] == "pca" and r["recomendado"] == "knn"
    r2 = aplicar_regla(d, GENERAL, "sin_restriccion", d.series, LIM, margen=0.02)
    assert r2["recomendado"] != "knn" and "knn" not in r2["equivalentes"]


def test_desempate_falsas_alertas_y_coste():
    m = medias_con(pca=0.50, knn=0.49)
    d = datos(m, ruido=0.001, fa={"knn": 0.5})
    assert aplicar_regla(d, GENERAL, "sin_restriccion", d.series, LIM)["recomendado"] == "knn"
    d2 = datos(m, ruido=0.001)
    # igual anticipacion y falsas alertas: gana la menor inferencia, y knn (indice 3) es mas rapido que pca (6)
    assert aplicar_regla(d2, GENERAL, "sin_restriccion", d2.series, LIM)["recomendado"] == "knn"


def test_anticipacion_nan_va_al_final():
    d = datos(medias_con(pca=0.50, knn=0.49), ruido=0.001, ant={"pca": 5.0})
    d.anticipacion[GENERAL]["knn"] = np.nan
    assert aplicar_regla(d, GENERAL, "sin_restriccion", d.series, LIM)["recomendado"] == "pca"


def test_sin_inferencia_con_pocas_series():
    d = datos(medias_con(pca=0.9, knn=0.5), n=10, ruido=0.01)
    assert significativos_frente_a(d.metrica[GENERAL], "pca") == set()


def test_friedman_no_rechaza_no_hay_significativos():
    r = np.random.default_rng(1)
    X = pd.DataFrame(r.random((12, 8)), columns=METODOS)
    # datos sin efecto: si Friedman no rechaza, el conjunto significativo es vacio
    from tfm.estadistica import friedman_iman_davenport
    if friedman_iman_davenport(X.to_numpy())["p_F"] >= 0.05:
        assert significativos_frente_a(X, "knn") == set()


def test_series_constantes_no_fallan():
    d = datos(medias_con(), ruido=0.0)
    assert significativos_frente_a(d.metrica[GENERAL], "pca") == set()


def test_perdida_oraculo_calculada_a_mano():
    X = pd.DataFrame({"a": [0.9, 0.2], "b": [0.5, 0.8]})
    assert perdida(X, "a", ["a", "b"]).tolist() == pytest.approx([0.0, 0.6])
    assert perdida(X, "b", ["a", "b"]).mean() == pytest.approx(0.2)


def test_oraculo_solo_entre_factibles():
    X = pd.DataFrame({"a": [0.9], "b": [0.5], "c": [0.4]})
    assert perdida(X, "c", ["b", "c"]).tolist() == pytest.approx([0.1])


def test_particiones_disjuntas_y_reproducibles():
    s = [f"s{i}" for i in range(23)]
    p1, p2 = particiones(s, 5, 7), particiones(s, 5, 7)
    assert p1 == p2
    evs = [x for _, e in p1 for x in e]
    assert sorted(evs) == sorted(s)
    for c, e in p1:
        assert not set(c) & set(e)


def test_validar_no_usa_serie_de_evaluacion_al_construir():
    m = {x: 0.7 for x in METODOS} | {"pca": 0.9, "knn": 0.5}
    d = datos(m, n=30, ruido=0.01, ant={"pca": 5.0})
    v = validar(d, LIM, 5, 3)
    assert len(v) == 10 and v["n_eval"].groupby(v["recursos"]).sum().eq(30).all()
    assert (v["recomendado"] == "pca").all() and v["suma_marco"].abs().max() < 0.2


def test_resumen_criterios():
    filas = []
    for k, rec in enumerate(["a", "a", "a", "a", "b"]):
        filas.append({"conjunto": "X", "particion": k, "tipo": GENERAL, "recursos": "limitados", "recomendado": rec,
                      "mejor_perfil": "a", "mejor_unico": "c", "n_eval": 2, "suma_marco": 0.2, "suma_unico": 0.4,
                      "suma_mejor_perfil": 0.2})
    p, c = resumir_validacion(pd.DataFrame(filas))
    assert p.iloc[0]["estable"] and p.iloc[0]["perdida_marco"] == pytest.approx(0.1)
    assert c.iloc[0]["valido"]
    filas[3]["recomendado"] = "b"
    _, c2 = resumir_validacion(pd.DataFrame(filas))
    assert not c2.iloc[0]["criterio_estabilidad"] and not c2.iloc[0]["valido"]


def test_mejor_unico_respeta_limites():
    c = coste_base()
    c.loc["pca", "modelo_mb"] = 50.0
    d = datos(medias_con(pca=0.9, knn=0.5), coste=c)
    assert mejor_unico(d, "sin_restriccion", d.series, LIM) == "pca"
    assert mejor_unico(d, "limitados", d.series, LIM) == "knn"


def test_dominados():
    m = pd.Series({"a": 0.5, "b": 0.6, "c": 0.7})
    i = pd.Series({"a": 2.0, "b": 1.0, "c": 3.0})
    assert dominados(m, i, ["a", "b", "c"]) == {"a"}
