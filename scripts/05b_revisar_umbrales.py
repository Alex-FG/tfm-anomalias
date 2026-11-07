"""Etapa 4c: revision de los umbrales de la Tabla 8 con la muestra manual (una sola vez).

Compara la clasificacion manual con la automatica, diagnostica por que no coinciden y busca, en
una rejilla fija, la combinacion de umbrales con mayor kappa. El kappa dentro de la muestra es
optimista, asi que tambien se estima ajustando con un conjunto y evaluando en el otro. No
modifica ningun archivo. Solo imprime estadisticas agregadas.

Uso:
    python scripts/05b_revisar_umbrales.py
"""
import copy
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from tfm.clasificacion import clasificar_segmento, desviaciones
from tfm.config import RAIZ, cargar_rutas, cargar_yaml
from tfm.datos import cargar_smd, cargar_yahoo
from tfm.revision import CATEGORIAS, reconstruir_muestra

CFG = cargar_yaml("protocolo.yaml")
CFG_INICIAL = {**CFG, "clasificacion_real": {**CFG["clasificacion_real"], **CFG["clasificacion_real_inicial"]}}
DATOS = cargar_yaml("datos.yaml")
RUTAS = cargar_rutas()


def reconstruir() -> pd.DataFrame:
    """Muestra con la clasificacion inicial (Tabla 8 original), verificada contra la clave."""
    m = reconstruir_muestra(CFG["clasificacion_real"], RAIZ / "results" / "clasificacion" / "inicial",
                            Path(RUTAS["resultados_brutos"]) / "revision_manual")
    assert (m["tipo"] == m["tipo_auto"]).all(), "la clasificacion inicial no coincide con la clave"
    return m


def cargar_series(m: pd.DataFrame) -> list:
    smd, a1 = {}, {n: v for n, v, _ in cargar_yahoo(RUTAS["yahoo"], "A1", DATOS)}
    filas = []
    for _, r in m.iterrows():
        if r["conjunto"] == "SMD":
            if r["serie"] not in smd:
                s = cargar_smd(RUTAS["smd"], r["serie"])
                smd[r["serie"]] = (np.vstack([s["train"], s["test"]]), len(s["train"]))
            x, n0 = smd[r["serie"]]
            x, a, b = x[:, int(r["metrica"]) - 1], int(r["a_prueba"]) + n0, int(r["b_prueba"]) + n0
        else:
            x = a1[r["serie"]]
            k2 = int(len(x) * 0.5)
            a, b = int(r["a_prueba"]) + k2, int(r["b_prueba"]) + k2
        filas.append((r["id"], r["conjunto"], r["tipo_manual"], r["tipo"], x, a, b))
    return filas


def variante(dm, rm, tf, sp, tm) -> dict:
    k = copy.deepcopy(CFG_INICIAL)
    t = k["clasificacion_real"]
    t["pico_abrupto"]["duracion_max"] = dm
    t["pico_abrupto"]["retorno_mediana_max"] = rm
    t["degradacion_gradual"]["t50_min_fraccion"] = tf
    t["degradacion_gradual"]["spearman_min"] = sp
    t["fallo_sostenido"]["abrupto"]["t50_max_muestras"] = tm
    return k


def main() -> None:
    m = reconstruir()
    filas = cargar_series(m)

    def kappa(cfg2, sub):
        f = [x for x in filas if sub(x)]
        auto = [clasificar_segmento(x[4], x[5], x[6], cfg2)["tipo"] for x in f]
        return cohen_kappa_score([x[2] for x in f], auto, labels=CATEGORIAS)

    print("Muestra reconstruida y verificada contra la clave:", len(filas), "segmentos")
    print("kappa con la Tabla 8 original:", round(kappa(CFG_INICIAL, lambda x: True), 3), "| con los umbrales revisados:", round(kappa(CFG, lambda x: True), 3))

    fallos = {"L > 5": 0, "D < 3": 0, "retorno": 0}
    n = 0
    for f in filas:
        if f[2] == "pico_abrupto" and f[3] == "no_clasificable":
            n += 1
            d, _ = desviaciones(f[4], f[5], f[6], 60)
            if f[6] - f[5] + 1 > 5:
                fallos["L > 5"] += 1
            elif np.abs(d).max() < 3:
                fallos["D < 3"] += 1
            else:
                fallos["retorno"] += 1
    print(f"Picos manuales que el algoritmo deja sin clasificar ({n}): criterio que falla primero {fallos}")

    rejilla = list(itertools.product([5, 8, 10], [1.5, 3, 6], [0.3, 0.2, 0.1], [0.6, 0.4, 0.3], [2, 5, 10]))

    def mejor(sub):
        res = [(kappa(variante(*p), sub), p) for p in rejilla]
        return max(res, key=lambda z: (z[0], [-v for v in z[1]]))

    nombres = ["pico_L_max", "retorno_max", "degr_t50_frac", "degr_spearman", "fallo_t50_max"]
    k_all, p_all = mejor(lambda x: True)
    print("\nMejor combinacion dentro de la muestra:", round(k_all, 3), dict(zip(nombres, p_all)))
    for tr, te in (("SMD", "A1"), ("A1", "SMD")):
        k_tr, p = mejor(lambda x: x[1] == tr)
        print(f"ajustada con {tr}: kappa {k_tr:.3f} -> evaluada en {te}: {kappa(variante(*p), lambda x: x[1] == te):.3f}"
              f" (Tabla 8 original en {te}: {kappa(CFG_INICIAL, lambda x: x[1] == te):.3f}; umbrales revisados: {kappa(CFG, lambda x: x[1] == te):.3f})  {dict(zip(nombres, p))}")


if __name__ == "__main__":
    main()
