import numpy as np

from tfm.revision import escala_landis_koch, hoja_de_contacto, kappa_de_cohen, muestra_revision


def test_muestra_respeta_fraccion_minimo_y_semilla():
    assert len(muestra_revision(470, 0.30, 30, 1)) == 141
    assert len(muestra_revision(50, 0.30, 30, 1)) == 30
    assert len(muestra_revision(20, 0.30, 30, 1)) == 20
    assert muestra_revision(470, 0.30, 30, 1) == muestra_revision(470, 0.30, 30, 1)
    assert muestra_revision(470, 0.30, 30, 1) != muestra_revision(470, 0.30, 30, 2)


def test_kappa_valores_conocidos():
    c = ["pico_abrupto", "degradacion_gradual", "fallo_sostenido", "no_clasificable"] * 5
    assert abs(kappa_de_cohen(c, c)["kappa"] - 1.0) < 1e-12
    mitad = c[:10] + ["pico_abrupto"] * 10
    r = kappa_de_cohen(c, mitad)
    assert 0 < r["kappa"] < 1 and abs(r["acuerdo"] - 0.6) < 1e-12      # coinciden 10 + 2 de 20


def test_kappa_calculado_a_mano():
    # 2 categorias usadas: p_o = 0,8; p_e = 0,5*0,5 + 0,5*0,5 = 0,5; kappa = (0,8 - 0,5) / 0,5 = 0,6
    manual = ["pico_abrupto"] * 5 + ["fallo_sostenido"] * 5
    auto = ["pico_abrupto"] * 4 + ["fallo_sostenido"] + ["fallo_sostenido"] * 4 + ["pico_abrupto"]
    assert abs(kappa_de_cohen(manual, auto)["kappa"] - 0.6) < 1e-12


def test_escala_landis_koch():
    assert escala_landis_koch(0.6) == "moderado" and escala_landis_koch(0.61) == "sustancial"
    assert escala_landis_koch(0.9) == "casi perfecto"


def test_hoja_de_contacto_crea_la_imagen(tmp_path):
    r = np.random.default_rng(0)
    items = [{"id": i, "x": r.normal(size=300), "a": 150, "b": 160} for i in range(6)]
    ruta = tmp_path / "hoja.png"
    hoja_de_contacto(items, ruta)
    assert ruta.exists() and ruta.stat().st_size > 1000
