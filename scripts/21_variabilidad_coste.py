"""Revision 2, E6: variabilidad del coste entre series y representatividad de las cinco series del protocolo.

Antes hay que medir el coste en mas series con scripts/11_coste.py (equipo libre, sin otras ejecuciones a la vez):
    python scripts/11_coste.py --conjuntos SMD --series 28 --salida results/revision2/coste/SMD
    python scripts/11_coste.py --conjuntos NAB,A1,A3,A4 --series 20 --salida results/revision2/coste/univariantes
Este script junta las dos mediciones en results/revision2/coste/coste.csv y resume, por conjunto y metodo, el
minimo, la mediana, el maximo y el coeficiente de variacion entre series, la correlacion de Spearman con el numero
de ventanas de entrenamiento y si la mediana de las cinco series del protocolo cae dentro del rango ampliado.
Tambien indica si algun metodo cambia de estado frente a los limites del apartado 4.7 con las medianas ampliadas.

Uso (segundos):
    python scripts/21_variabilidad_coste.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from tfm.config import RAIZ, cargar_yaml
from tfm.marco import coste_por_metrica, estado_limites

COLS = {"t_entrenamiento_s": "entrenamiento_s", "t_inferencia_ms_por_1000": "inferencia_ms_1000",
        "tamano_modelo_mb": "modelo_mb", "memoria_entrenamiento_mb": "memoria_mb"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrada", default=str(RAIZ / "results" / "revision2" / "coste"))
    ap.add_argument("--original", default=str(RAIZ / "results" / "coste" / "coste.csv"))
    a = ap.parse_args()
    ent = Path(a.entrada)
    partes = [pd.read_csv(p) for p in sorted(ent.glob("*/coste.csv"))]
    if not partes:
        raise SystemExit(f"No hay mediciones en {ent}/*/coste.csv: ejecuta antes scripts/11_coste.py (ver la ayuda)")
    am = pd.concat(partes, ignore_index=True)
    am.to_csv(ent / "coste.csv", index=False)
    orig = pd.read_csv(a.original)
    filas = []
    for (c, m), g in am.groupby(["conjunto", "metodo"]):
        o = orig[(orig["conjunto"] == c) & (orig["metodo"] == m)]
        f = {"conjunto": c, "metodo": m, "n_series": g["serie"].nunique()}
        for col, nom in COLS.items():
            v = g[col].to_numpy(dtype=float)
            f[f"{nom}_min"], f[f"{nom}_mediana"], f[f"{nom}_max"] = v.min(), np.median(v), v.max()
            f[f"{nom}_cv"] = float(v.std(ddof=1) / v.mean()) if len(v) > 1 and v.mean() > 0 else np.nan
            f[f"{nom}_mediana_5_series"] = float(o[col].median()) if len(o) else np.nan
            f[f"{nom}_5_series_en_rango"] = bool(len(o) and v.min() <= o[col].median() <= v.max())
        r = spearmanr(g["n_ventanas_entren"], g["t_inferencia_ms_por_1000"]) if g["n_ventanas_entren"].nunique() > 2 \
            else None
        f["spearman_inferencia_ventanas"] = float(r.statistic) if r is not None else np.nan
        filas.append(f)
    res = pd.DataFrame(filas)
    res.to_csv(ent / "variabilidad.csv", index=False)
    # estado frente a los limites con las medianas ampliadas y con las de las cinco series
    lim = cargar_yaml("protocolo.yaml")["regla_decision"]["limites_por_metrica"]
    est = []
    for c in sorted(am["conjunto"].unique()):
        e_am = estado_limites(coste_por_metrica(am[am["conjunto"] == c]), lim)["cumple"]
        e_or = estado_limites(coste_por_metrica(orig[orig["conjunto"] == c]), lim)["cumple"]
        for m in e_am.index:
            est.append({"conjunto": c, "metodo": m, "cumple_ampliado": bool(e_am[m]), "cumple_5_series": bool(e_or.get(m)),
                        "cambia": bool(e_am[m]) != bool(e_or.get(m))})
    pd.DataFrame(est).to_csv(ent / "limites.csv", index=False)
    pd.set_option("display.width", 220)
    print(res[["conjunto", "metodo", "n_series", "inferencia_ms_1000_min", "inferencia_ms_1000_mediana",
               "inferencia_ms_1000_max", "inferencia_ms_1000_cv", "inferencia_ms_1000_mediana_5_series"]].round(3)
          .to_string(index=False))
    print("\nCambios de estado frente a los limites:", int(pd.DataFrame(est)["cambia"].sum()))
    print("Guardado en", ent)


if __name__ == "__main__":
    main()
