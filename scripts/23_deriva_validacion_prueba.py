"""Revision 2, E8: contrasta la hipotesis de que la deriva entre validacion y prueba explica las muestras en alerta.

Para cada serie mide, sobre la serie escalada con el entrenamiento, la fraccion de instantes de la prueba con alguna
metrica fuera del intervalo [0,5 %; 99,5 %] de la validacion y el desplazamiento de la mediana. Despues calcula,
por conjunto y metodo, la correlacion de Spearman entre esa fraccion y la fraccion de muestras en falsa alerta de
results/metricas (media entre semillas). Solo se guardan agregados: los valores por serie van a resultados_brutos,
fuera de Git, porque en Yahoo derivan de datos que no se pueden redistribuir.

Escribe results/revision2/deriva/correlacion.csv y resumen.csv.

Uso (unos minutos):
    python scripts/23_deriva_validacion_prueba.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from tfm.config import RAIZ, cargar_rutas, cargar_yaml
from tfm.experimento import escalar, series_de
from tfm.revision2 import deriva

CONJUNTOS = ["NAB", "A1", "A3", "A4", "SMD"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conjuntos", default=",".join(CONJUNTOS))
    ap.add_argument("--metricas", default=str(RAIZ / "results" / "metricas" / "metricas_serie.csv"))
    ap.add_argument("--salida", default=str(RAIZ / "results" / "revision2" / "deriva"))
    ap.add_argument("--privado", default=None, help="carpeta de los valores por serie (por defecto, resultados_brutos)")
    a = ap.parse_args()
    cfg, datos, rutas = cargar_yaml("protocolo.yaml"), cargar_yaml("datos.yaml"), cargar_rutas()
    q = tuple(cargar_yaml("revision_2.yaml")["deriva"]["cuantiles_validacion"])
    filas = []
    for c in a.conjuntos.split(","):
        for s in series_de(c, rutas, cfg, datos):
            filas.append({"conjunto": c, "serie": s.nombre, **deriva(escalar(s), s.va, s.te, q)})
        print(f"[{c}] hecho", flush=True)
    D = pd.DataFrame(filas)
    priv = Path(a.privado) if a.privado else Path(rutas["resultados_brutos"]) / "revision2" / "deriva"
    priv.mkdir(parents=True, exist_ok=True)
    D.to_csv(priv / "deriva_por_serie.csv", index=False)
    ms = pd.read_csv(a.metricas).groupby(["conjunto", "serie", "metodo"], as_index=False)["alertas_muestra"].mean()
    X = ms.merge(D, on=["conjunto", "serie"])
    cor = []
    for (c, m), g in X.groupby(["conjunto", "metodo"]):
        r = spearmanr(g["fuera"], g["alertas_muestra"])
        cor.append({"conjunto": c, "metodo": m, "n_series": len(g), "spearman": float(r.statistic), "p": float(r.pvalue),
                    "alertas_muestra_media": g["alertas_muestra"].mean()})
    res = D.groupby("conjunto").agg(n_series=("serie", "count"), fuera_mediana=("fuera", "median"),
                                    fuera_p75=("fuera", lambda v: float(np.quantile(v, 0.75))),
                                    desplazamiento_mediana=("desplazamiento", "median")).reset_index()
    sal = Path(a.salida)
    sal.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cor).to_csv(sal / "correlacion.csv", index=False)
    res.to_csv(sal / "resumen.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))
    print(pd.DataFrame(cor).round(3).to_string(index=False))
    print("Guardado en", sal, "(por serie en", priv, ")")


if __name__ == "__main__":
    main()
