"""Pruebas de los detectores con datos de juguete (no son experimentos)."""
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from tfm.config import cargar_yaml
from tfm.detectores import crear
from tfm.preprocesamiento import EscaladorRobusto, ventanas_causales
from tfm.rejillas import CLAVES, configuraciones

CFG = cargar_yaml("protocolo.yaml")
W_LEN = 16


def serie_juguete(n=3000, semilla=1):
    """Seno con ruido y 30 picos grandes en la mitad final; etiqueta = instante del pico."""
    r = np.random.default_rng(semilla)
    t = np.arange(n)
    x = np.sin(2 * np.pi * t / 50) + 0.1 * r.normal(size=n)
    pos = r.choice(np.arange(n // 2, n - 5), size=30, replace=False)
    x[pos] += 3.0
    y = np.zeros(n, dtype=int)
    y[pos] = 1
    return x, y


def preparar():
    x, y = serie_juguete()
    k = len(x) // 2
    esc = EscaladorRobusto().fit(x[:k])
    xs = esc.transform(x)
    W_tr, _ = ventanas_causales(xs[:k], W_LEN)
    W_te, idx = ventanas_causales(xs[k:], W_LEN, previo=xs[:k])
    # una ventana es anomala si contiene el pico en cualquier posicion: tras el pico, las
    # siguientes w - 1 ventanas lo siguen conteniendo (por eso el protocolo usa w_eval)
    y_te = y[k:]
    etiqueta = np.array([y_te[max(0, i - W_LEN + 1): i + 1].any() for i in idx]).astype(int)
    return xs[:k], xs[k:], W_tr, W_te, etiqueta


# AUC minima: IF queda por debajo porque sus cortes paralelos a los ejes no aislan mejor un valor
# fuera del rango de entrenamiento que el maximo observado (comprobado con valores de 50 sigma);
# el resto supera 0,95. Es un control de que el codigo funciona, no una comparacion de metodos.
@pytest.mark.parametrize("metodo,params,auc_min", [
    ("isolation_forest", {"n_estimators": 100, "max_samples": 128}, 0.75),
    ("extended_isolation_forest", {"ndim": 2, "ntrees": 100}, 0.95),
    ("knn", {"k": 10}, 0.95),
    ("lof", {"k": 20}, 0.95),
    ("ocsvm", {"nu": 0.05, "gamma": "gamma0"}, 0.95),
    ("pca", {"varianza_retenida": 0.90}, 0.95),
])
def test_detectores_de_ventanas_separan_los_picos(metodo, params, auc_min):
    _, _, W_tr, W_te, etiqueta = preparar()
    det = crear(metodo, params, CFG, semilla=3).ajustar(W_tr)
    s = det.puntuar(W_te)
    assert s.shape == (len(W_te),) and np.isfinite(s).all()
    assert roc_auc_score(etiqueta, s) > auc_min


def test_autoencoder_separa_los_picos():
    _, _, W_tr, W_te, etiqueta = preparar()
    det = crear("autoencoder", {"dim_latente": 8, "tasa_aprendizaje": 1e-3}, CFG, semilla=3)
    det.max_epocas = 15
    s = det.ajustar(W_tr).puntuar(W_te)
    assert roc_auc_score(etiqueta, s) > 0.95


def test_linea_base_usa_la_serie():
    X_tr, X_te, _, _, _ = preparar()
    det = crear("linea_base", {}, CFG).ajustar(X_tr)
    s = det.puntuar(X_te)
    assert s.shape == (len(X_te),) and det.usa_ventanas is False


def test_linea_base_respaldo_cuando_mad_es_cero():
    X = np.zeros((100, 2))
    X[::10, 0] = 1.0                     # metrica 0: casi siempre cero (MAD nula, DAM positiva)
    det = crear("linea_base", {}, CFG).ajustar(X)      # metrica 1: constante
    assert det.n_con_respaldo_ == 1 and det.n_constantes_ == 1
    assert det.escala_[1] == 1.0 and det.escala_[0] > 0


def test_isolation_forest_es_reproducible_con_la_misma_semilla():
    _, _, W_tr, W_te, _ = preparar()
    a = crear("isolation_forest", {"n_estimators": 100, "max_samples": 128}, CFG, 5).ajustar(W_tr).puntuar(W_te)
    b = crear("isolation_forest", {"n_estimators": 100, "max_samples": 128}, CFG, 5).ajustar(W_tr).puntuar(W_te)
    assert np.array_equal(a, b)


def test_if_con_menos_ventanas_que_la_submuestra_usa_todas():
    W = np.random.default_rng(0).normal(size=(100, 8))
    s = crear("isolation_forest", {"n_estimators": 100, "max_samples": 256}, CFG).ajustar(W).puntuar(W)
    assert len(s) == 100


@pytest.mark.parametrize("conjunto", ["nab", "yahoo", "smd"])
def test_rejillas_tienen_12_configuraciones(conjunto):
    for metodo in CLAVES:
        confs = configuraciones(metodo, conjunto, CFG)
        assert len(confs) == 12, metodo
        assert len({tuple(sorted(c.items())) for c in confs}) == 12
