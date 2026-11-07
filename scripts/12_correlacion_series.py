"""D20: correlacion de Spearman entre series y sensibilidad de Friedman (apartado 4.6).

Mide la dependencia entre series como amenaza a la validez: los pares con |rho| >= 0,8 se agrupan y se
repite Friedman conservando una sola serie por grupo. Se calcula en NAB (por fecha, sobre el tramo de
entrenamiento que comparten dos series) y en SMD (media de la correlacion de las 38 metricas entre servidores,
sobre el tramo de entrenamiento). No es calculable en Yahoo: su marca de tiempo es un contador sin calendario.

Escribe en results/correlacion/: pares_NAB.csv, pares_SMD.csv, grupos.csv y friedman_sensibilidad.csv.

Uso:
    python scripts/12_correlacion_series.py
"""
from tfm.entorno import fijar_un_hilo

fijar_un_hilo()      # debe ir antes de importar numpy, scikit-learn o TensorFlow

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from tfm.config import RAIZ, cargar_rutas, cargar_yaml
from tfm.datos import SMD_MAQUINAS, cargar_nab, cargar_smd, listar_nab
from tfm.estadistica import comparar_metodos, grupos_correlacionados, matriz_spearman

UMBRAL = 0.8
MIN_COMUN = 100
METODOS = ["linea_base", "isolation_forest", "extended_isolation_forest", "knn", "lof", "ocsvm", "pca", "autoencoder"]


def correlacion_nab(rutas, cfg):
    nombres = listar_nab(rutas["nab"])
    fr = cfg["particiones"]["nab"][0]
    series = []
    for n in nombres:
        df = cargar_nab(rutas["nab"], n)["df"]
        k = int(len(df) * fr)
        series.append(df.iloc[:k].set_index("timestamp")["value"])
    k = len(nombres)
    rho = np.full((k, k), np.nan)
    filas = []
    for i, j in combinations(range(k), 2):
        comun = series[i].index.intersection(series[j].index)
        if len(comun) >= MIN_COMUN and series[i][comun].nunique() > 1 and series[j][comun].nunique() > 1:
            r = float(stats.spearmanr(series[i][comun], series[j][comun]).statistic)
            rho[i, j] = rho[j, i] = r
            filas.append({"a": nombres[i], "b": nombres[j], "n_comun": len(comun), "rho": r})
    return nombres, rho, pd.DataFrame(filas)


def correlacion_smd(rutas, cfg):
    fr = cfg["particiones"]["smd"]["entrenamiento_original"][0]
    entren = []
    for m in SMD_MAQUINAS:
        t = cargar_smd(rutas["smd"], m)["train"]
        entren.append(t[: int(len(t) * fr)])
    n = min(len(t) for t in entren)
    por_metrica = [matriz_spearman(np.vstack([t[:n, j] for t in entren])) for j in range(entren[0].shape[1])]
    pila = np.stack(por_metrica)                                    # (metricas, servidores, servidores)
    with np.errstate(all="ignore"):
        media = np.nanmean(pila, axis=0)
    k = len(SMD_MAQUINAS)
    filas = [{"a": SMD_MAQUINAS[i], "b": SMD_MAQUINAS[j], "rho_media": float(media[i, j]),
              "rho_mediana": float(np.nanmedian(pila[:, i, j])), "n_metricas": int(np.isfinite(pila[:, i, j]).sum())}
             for i, j in combinations(range(k), 2)]
    return SMD_MAQUINAS, media, pd.DataFrame(filas)


def sensibilidad(conjunto, nombres, grupos, metricas):
    g = pd.DataFrame({"serie": nombres, "grupo": grupos})
    g["conservada"] = ~g.duplicated("grupo")                          # se conserva la primera serie de cada grupo
    filas = []
    por_serie = metricas[metricas["conjunto"] == conjunto].groupby(["serie", "metodo"], as_index=False).mean(numeric_only=True)
    for metrica in ("vus_pr", "auc_pr"):
        w = por_serie.pivot(index="serie", columns="metodo", values=metrica)[METODOS].dropna()
        for etiqueta, series in (("todas", list(w.index)), ("una por grupo", [s for s in w.index if s in set(g[g.conservada].serie)])):
            sub = w.loc[series]
            fila = {"conjunto": conjunto, "metrica": metrica, "conjunto_de_series": etiqueta, "N": len(sub)}
            if len(sub) > 10:
                r = comparar_metodos(sub.to_numpy(), METODOS)
                fila.update({"p_F": r["friedman"]["p_F"], "dif_critica": r["cd"], "mejor_metodo": r["rangos"].idxmin(),
                             "rango_mejor": float(r["rangos"].min())})
            else:
                fila["nota"] = "diez series o menos: se describe sin pruebas inferenciales"
            filas.append(fila)
    return g, filas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", default=str(RAIZ / "results" / "correlacion"))
    ap.add_argument("--metricas", default=str(RAIZ / "results" / "metricas" / "metricas_serie.csv"))
    a = ap.parse_args()
    cfg, rutas = cargar_yaml("protocolo.yaml"), cargar_rutas()
    sal = Path(a.salida)
    sal.mkdir(parents=True, exist_ok=True)
    metricas = pd.read_csv(a.metricas)
    todos_g, todas_f = [], []
    for conjunto, fun in (("NAB", correlacion_nab), ("SMD", correlacion_smd)):
        nombres, rho, pares = fun(rutas, cfg)
        pares.to_csv(sal / f"pares_{conjunto}.csv", index=False)
        col = "rho" if "rho" in pares else "rho_media"
        altos = pares[pares[col].abs() >= UMBRAL] if len(pares) else pares
        print(f"\n== {conjunto}: {len(nombres)} series, {len(pares)} pares comparables, "
              f"{len(altos)} con |rho| >= {UMBRAL} ({'maximo ' + format(pares[col].abs().max(), '.3f') if len(pares) else 'sin pares'})")
        g, filas = sensibilidad(conjunto, nombres, grupos_correlacionados(np.nan_to_num(rho, nan=0.0), UMBRAL), metricas)
        g.insert(0, "conjunto", conjunto)
        todos_g.append(g)
        todas_f += filas
        print(f"grupos: {g['grupo'].nunique()} (series que se conservan: {int(g['conservada'].sum())} de {len(g)})")
    pd.concat(todos_g).to_csv(sal / "grupos.csv", index=False)
    df = pd.DataFrame(todas_f)
    df.to_csv(sal / "friedman_sensibilidad.csv", index=False)
    print("\nSensibilidad de Friedman (todas las series frente a una por grupo):")
    print(df.round(4).to_string(index=False))
    print("\nYahoo (A1, A3 y A4): no calculable, la marca de tiempo es un contador sin calendario.")
    print("Guardado en", sal)


if __name__ == "__main__":
    main()
