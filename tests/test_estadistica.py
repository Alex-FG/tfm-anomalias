import numpy as np
import pytest
from scipy import stats

from tfm.estadistica import (comparar_metodos, diferencia_critica_nemenyi, friedman_iman_davenport,
                             intervalo_wilson, rangos, remuestreo_series, wilcoxon_holm)


def test_rangos_con_empates():
    assert rangos([[3.0, 1.0, 2.0], [5.0, 5.0, 1.0]]).tolist() == [[1.0, 3.0, 2.0], [1.5, 1.5, 3.0]]


def test_diferencia_critica_de_nemenyi_coincide_con_demsar():
    assert diferencia_critica_nemenyi(8, 28) == pytest.approx(1.98, abs=0.01)         # valor del capitulo 4
    assert diferencia_critica_nemenyi(8, 15) == pytest.approx(2.71, abs=0.01)
    assert diferencia_critica_nemenyi(5, 14) == pytest.approx(1.63, abs=0.02)         # ejemplo de Demsar (2006): 1,63


def test_friedman_iman_davenport_valores_conocidos():
    r = np.random.default_rng(0)
    X = r.normal(size=(40, 5))
    X[:, 0] += 1.5                                         # un metodo claramente mejor
    f = friedman_iman_davenport(X)
    assert f["rangos_medios"].argmin() == 0 and f["p_F"] < 1e-6 and f["p_chi2"] < 1e-6
    chi, _ = stats.friedmanchisquare(*X.T)
    assert f["F"] == pytest.approx((40 - 1) * chi / (40 * 4 - chi))
    sin_efecto = friedman_iman_davenport(r.normal(size=(40, 5)))
    assert sin_efecto["p_F"] > 0.01


def test_comparar_metodos_exige_ambos_procedimientos():
    r = np.random.default_rng(1)
    X = r.normal(size=(60, 4))
    X[:, 0] += 3.0
    res = comparar_metodos(X, ["a", "b", "c", "d"])
    p = res["pares"]
    ab = p[(p.a == "a") & (p.b == "b")].iloc[0]
    assert ab["significativo"] and ab["mediana_dif"] > 2
    bc = p[(p.a == "b") & (p.b == "c")].iloc[0]
    assert not bc["significativo"]
    assert len(p) == 6 and (p["p_holm"] >= p["p"]).all()


def test_wilcoxon_con_diferencias_nulas_no_falla():
    X = np.ones((10, 3))
    assert (wilcoxon_holm(X, ["a", "b", "c"])["p"] == 1.0).all()


def test_intervalo_de_wilson_valores_conocidos():
    lo, hi = intervalo_wilson(50, 100)
    assert lo == pytest.approx(0.404, abs=0.001) and hi == pytest.approx(0.596, abs=0.001)
    lo, hi = intervalo_wilson(0, 20)
    assert lo == pytest.approx(0.0, abs=1e-12) and 0 < hi < 0.2
    assert np.isnan(intervalo_wilson(0, 0)[0])


def test_remuestreo_de_series_contiene_a_la_media():
    v = np.random.default_rng(2).normal(10, 2, size=60)
    lo, hi = remuestreo_series(v, 500)
    assert lo < v.mean() < hi and hi - lo < 2.5


def test_matriz_spearman_y_grupos():
    from tfm.estadistica import grupos_correlacionados, matriz_spearman
    t = np.arange(200, dtype=float)
    r = np.random.default_rng(0).normal(size=(2, 200))
    X = np.vstack([t, t ** 2, -t, r[0], np.ones(200)])
    rho = matriz_spearman(X)
    assert rho[0, 1] == pytest.approx(1.0) and rho[0, 2] == pytest.approx(-1.0) and abs(rho[0, 3]) < 0.3
    assert np.isnan(rho[4, 0])
    g = grupos_correlacionados(rho, 0.8)
    assert g[0] == g[1] == g[2] and g[3] != g[0] and g[4] != g[0]
