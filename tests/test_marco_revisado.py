"""Pruebas de la regla revisada (no inferioridad, Pareto y tiempo en falsa alerta) con datos sinteticos."""
from functools import partial

import numpy as np
import pandas as pd

from tfm.marco import (GENERAL, METODOS, DatosConjunto, aplicar_regla, aplicar_regla_revisada, no_inferiores,
                       resumir_validacion, validar)

LIM = {"inferencia_ms_ventana": 1, "entrenamiento_s": 60, "modelo_mb": 5, "memoria_proceso_mb": 512}


def coste_base():
    c = pd.DataFrame({"inferencia_ms_ventana": 0.01, "entrenamiento_s": 1.0, "modelo_mb": 1.0, "memoria_proceso_mb": 10.0},
                     index=METODOS)
    c["inferencia_ms_ventana"] = np.linspace(0.01, 0.08, 8)       # linea_base la mas barata, autoencoder la mas cara
    return c


def datos(medias, n=40, ruido=0.02, ant=None, fa=None, ta=None, coste=None, semilla=0):
    r = np.random.default_rng(semilla)
    series = [f"s{i:02d}" for i in range(n)]
    X = pd.DataFrame({m: medias[m] + ruido * r.standard_normal(n) for m in METODOS}, index=series)
    A = pd.DataFrame({m: (ant or {}).get(m, 0.0) for m in METODOS}, index=series)
    F = pd.DataFrame({m: (fa or {}).get(m, 1.0) for m in METODOS}, index=series)
    T = pd.DataFrame({m: (ta or {}).get(m, 0.1) for m in METODOS}, index=series)
    return DatosConjunto("X", {GENERAL: X}, {GENERAL: A}, F, coste if coste is not None else coste_base(), series, T)


def medias_con(**kw):
    return {m: kw.get(m, 0.1) for m in METODOS}


def test_no_inferior_si_la_diferencia_es_pequena_y_precisa():
    d = datos(medias_con(pca=0.50, autoencoder=0.49), ruido=0.01)
    X = d.metrica[GENERAL]
    s, tabla = no_inferiores(X, "pca", list(X.columns), 0.05, replicas=2000, semilla=1)
    assert "autoencoder" in s
    assert "knn" not in s                                    # 0,40 por debajo
    fila = tabla.set_index("metodo").loc["autoencoder"]
    assert fila["limite_superior"] < 0.05 and fila["p_holm"] <= 0.05


def test_falta_de_significacion_no_basta_para_equivaler():
    # diferencia media de 0,19 con mucha variabilidad: la regla v1 podia tratarlo como equivalente
    d = datos(medias_con(linea_base=0.73, autoencoder=0.54), n=56, ruido=0.30, semilla=3)
    s, _ = no_inferiores(d.metrica[GENERAL], "linea_base", METODOS, 0.05, replicas=2000, semilla=1)
    assert "autoencoder" not in s


def test_sin_inferencia_con_diez_series_o_menos():
    d = datos(medias_con(pca=0.5, autoencoder=0.5), n=10, ruido=0.0)
    s, tabla = no_inferiores(d.metrica[GENERAL], "pca", METODOS, 0.05)
    assert s == set() and not tabla["no_inferior"].any()


def test_holm_es_monotono_y_mas_estricto():
    d = datos(medias_con(pca=0.50, autoencoder=0.47, knn=0.46, lof=0.48), ruido=0.03)
    _, tabla = no_inferiores(d.metrica[GENERAL], "pca", METODOS, 0.05, replicas=2000, semilla=2)
    t = tabla.sort_values("p")
    assert (t["p_holm"].diff().dropna() >= -1e-12).all()
    assert (t["p_holm"] >= t["p"] - 1e-12).all()


def test_regla_revisada_no_recomienda_un_metodo_mucho_peor():
    # el autoencoder tiene mas anticipacion, pero detecta mucho menos: ya no entra en el conjunto equivalente
    d = datos(medias_con(linea_base=0.73, autoencoder=0.54), n=56, ruido=0.30, ant={"autoencoder": 60.0}, semilla=3)
    r = aplicar_regla_revisada(d, GENERAL, "sin_restriccion", d.series, LIM, replicas=2000)
    assert r["recomendado"] == "linea_base"
    assert "autoencoder" not in r["equivalentes"]


def test_filtro_de_pareto_quita_dominados_del_desempate():
    # lof y autoencoder son no inferiores a pca; el autoencoder detecta algo menos que lof y es mas caro,
    # de modo que esta dominado aunque tenga la mayor anticipacion
    d = datos(medias_con(pca=0.50, lof=0.495, autoencoder=0.49), ruido=0.005, ant={"autoencoder": 30.0, "lof": 5.0})
    r = aplicar_regla_revisada(d, GENERAL, "sin_restriccion", d.series, LIM, replicas=2000)
    assert "autoencoder" in r["equivalentes"] and "autoencoder" in r["dominados"]
    assert r["recomendado"] != "autoencoder"


def test_desempate_por_tiempo_en_alerta_y_no_por_eventos():
    # mismas medias y misma anticipacion; knn tiene menos eventos por dia pero mas tiempo en alerta
    c = coste_base()
    c["inferencia_ms_ventana"] = 0.01
    c.loc["lof", "inferencia_ms_ventana"] = 0.005             # knn detecta una pizca mas y lof es mas barato: ninguno domina
    d = datos(medias_con(knn=0.5, lof=0.5), ruido=0.0, fa={"knn": 0.1, "lof": 0.9}, ta={"knn": 0.30, "lof": 0.05},
              coste=c)
    d.metrica[GENERAL]["knn"] += 1e-9                         # knn es el mejor por media por una diferencia minima
    r = aplicar_regla_revisada(d, GENERAL, "sin_restriccion", d.series, LIM, replicas=500)
    assert set(r["candidatos"]) >= {"knn", "lof"}
    assert r["recomendado"] == "lof"
    v1 = aplicar_regla(d, GENERAL, "sin_restriccion", d.series, LIM)
    assert v1["recomendado"] == "knn"                         # la regla original desempataba por eventos


def test_validacion_con_la_regla_revisada():
    d = datos(medias_con(pca=0.5, autoencoder=0.3), n=60, ruido=0.05)
    v = validar(d, LIM, 5, 7, 0.05, regla=partial(aplicar_regla_revisada, replicas=500, semilla=1))
    p, cj = resumir_validacion(v)
    assert len(v) == 10 and set(v["recomendado"]) == {"pca"}
    assert bool(cj["criterio_estabilidad"].iloc[0])
