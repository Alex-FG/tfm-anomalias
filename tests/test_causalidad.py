"""Pruebas de causalidad y de ausencia de fuga de informacion (apartado 4.2)."""
import numpy as np

from tfm.preprocesamiento import (EscaladorRobusto, imputar_causal, particionar_fracciones,
                                  particionar_smd, ventanas_causales)

RNG = np.random.default_rng(0)


def test_imputacion_rellena_huecos_cortos_con_ultima_observacion():
    x = np.array([1.0, np.nan, np.nan, 4.0])
    assert imputar_causal(x).tolist() == [1.0, 1.0, 1.0, 4.0]


def test_imputacion_huecos_largos_solo_rellena_las_primeras_cinco():
    x = np.array([2.0] + [np.nan] * 8 + [9.0])
    y = imputar_causal(x, max_hueco=5)
    assert (y[1:6] == 2.0).all() and np.isnan(y[6:9]).all() and y[9] == 9.0


def test_imputacion_no_usa_el_futuro():
    x = RNG.normal(size=200)
    x[RNG.random(200) < 0.1] = np.nan
    y = imputar_causal(x)
    for t in (30, 90, 150):
        x2 = x.copy()
        x2[t + 1:] = RNG.normal(size=len(x2) - t - 1)
        assert np.array_equal(imputar_causal(x2)[:t + 1], y[:t + 1], equal_nan=True)


def test_particiones_cronologicas_y_sin_solapamiento():
    x = np.arange(1243)
    tr, va, te = particionar_fracciones(x)
    assert len(tr) == 372 and len(tr) + len(va) + len(te) == len(x)
    assert tr.max() < va.min() and va.max() < te.min()


def test_particion_smd():
    tr, va, te = particionar_smd(np.arange(100), np.arange(100, 150))
    assert len(tr) == 80 and len(va) == 20 and len(te) == 50
    assert tr.max() < va.min()


def test_escalador_solo_depende_del_entrenamiento():
    entren = RNG.normal(5, 2, size=500)
    a = EscaladorRobusto().fit(entren)
    b = EscaladorRobusto().fit(entren)
    _ = b.transform(RNG.normal(100, 50, size=300))     # transformar otros datos no cambia el ajuste
    assert a.mediana_ == b.mediana_ and a.escala_ == b.escala_
    assert abs(np.median(a.transform(entren))) < 1e-12


def test_escalador_iqr_nulo_usa_escala_uno():
    e = EscaladorRobusto().fit(np.ones(50))
    assert e.escala_ == 1.0 and e.transform(np.array([3.0]))[0] == 2.0


def test_ventanas_terminan_en_el_instante_y_conservan_el_orden():
    x = RNG.normal(size=(60, 3))
    W, idx = ventanas_causales(x, w=5)
    assert W.shape == (56, 15) and idx[0] == 4 and idx[-1] == 59
    for k in (0, 10, 55):
        assert np.array_equal(W[k], x[idx[k] - 4: idx[k] + 1].ravel())


def test_ventanas_no_usan_el_futuro():
    x = RNG.normal(size=(300, 2))
    W, idx = ventanas_causales(x, w=16)
    for t in (50, 120, 250):
        x2 = x.copy()
        x2[t + 1:] = RNG.normal(size=(len(x2) - t - 1, 2))
        W2, idx2 = ventanas_causales(x2, w=16)
        corte = idx <= t
        assert np.array_equal(W2[idx2 <= t], W[corte])


def test_ventanas_con_contexto_del_tramo_anterior_equivalen_a_la_serie_completa():
    x = np.arange(100, dtype=float)
    tr, va, _ = particionar_fracciones(x)
    W_full, idx_full = ventanas_causales(x, w=8)
    W_va, idx_va = ventanas_causales(va, w=8, previo=tr)
    inicio = len(tr)
    esperado = W_full[(idx_full >= inicio) & (idx_full < inicio + len(va))]
    assert idx_va[0] == 0 and len(idx_va) == len(va)      # la primera ventana ya tiene contexto
    assert np.array_equal(W_va, esperado)


def test_ventanas_se_descartan_si_contienen_nan():
    x = np.arange(20, dtype=float)
    x[10] = np.nan
    _, idx = ventanas_causales(x, w=4)
    assert not any(10 <= i <= 13 for i in idx)      # ventanas de 4 que incluyen el instante 10
    assert 9 in idx and 14 in idx
