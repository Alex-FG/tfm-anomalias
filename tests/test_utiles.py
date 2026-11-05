import numpy as np

from tfm.utiles import clave_natural, segmentos


def test_segmentos_basico():
    assert segmentos([0, 1, 1, 0, 0, 1, 0, 1, 1]) == [(1, 2), (5, 5), (7, 8)]


def test_segmentos_vacio_y_completo():
    assert segmentos(np.zeros(5)) == []
    assert segmentos(np.ones(4)) == [(0, 3)]


def test_orden_natural():
    nombres = ["a10.csv", "a2.csv", "a1.csv"]
    assert sorted(nombres, key=clave_natural) == ["a1.csv", "a2.csv", "a10.csv"]
