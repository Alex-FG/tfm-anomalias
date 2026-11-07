"""Etapa 13: resumen y analisis estadistico por conjunto, con la serie como unidad experimental.

Lee las tablas de scripts/09_calcular_metricas.py y escribe en results/resumen/:
  resumen_metodos.csv        medias y medianas por conjunto y metodo (semillas promediadas por serie)
  friedman.csv, rangos.csv, pares.csv   Friedman con Iman-Davenport, rangos medios, Nemenyi y Wilcoxon-Holm
  temporal.csv               latencia y anticipacion respecto a la linea base en anomalias reales
  sinteticas_deteccion.csv   tasa de deteccion por tipo con Wilson e intervalo por remuestreo de series
  sinteticas_friedman.csv    Friedman sobre la tasa de deteccion por serie y tipo
  sinteticas_temporal.csv    latencia, anticipaciones y correlacion de Spearman en anomalias inyectadas

Uso:
    python scripts/10_resumen_estadistico.py
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from tfm.config import RAIZ, cargar_rutas
from tfm.estadistica import comparar_metodos, intervalo_wilson, remuestreo_series
from tfm.metricas import MIN_POR_MUESTRA

METODOS = ["linea_base", "isolation_forest", "extended_isolation_forest", "knn", "lof", "ocsvm", "pca", "autoencoder"]
PRINCIPALES = {"vus_pr": 1, "auc_pr": 1, "f1_ev": 1, "fa_dia": -1}      # signo: +1 mayor es mejor; -1 menor es mejor
COLS = ["auc_roc", "auc_pr", "vus_pr", "precision_ev", "recall_ev", "f1_ev", "fa_dia", "alertas_muestra",
        "recall_ev_5", "f1_ev_5", "fa_dia_5", "alertas_muestra_5"]
TIPOS = [("pico_abrupto", None), ("degradacion_gradual", None), ("fallo_sostenido", None),
         ("fallo_sostenido", "cambio_nivel"), ("fallo_sostenido", "congelada")]


def comparar(wide: pd.DataFrame, signo: int):
    wide = wide[[m for m in METODOS if m in wide.columns]].dropna()
    return comparar_metodos(signo * wide.to_numpy(), list(wide.columns)), len(wide)


def cuantiles(v):
    v = pd.Series(v).dropna()
    return (v.median(), v.quantile(0.25), v.quantile(0.75)) if len(v) else (np.nan,) * 3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metricas", default=str(RAIZ / "results" / "metricas"))
    ap.add_argument("--sinteticas", default=None)
    ap.add_argument("--salida", default=str(RAIZ / "results" / "resumen"))
    a = ap.parse_args()
    sal = Path(a.salida)
    sal.mkdir(parents=True, exist_ok=True)
    ms = pd.read_csv(Path(a.metricas) / "metricas_serie.csv")
    ev = pd.read_csv(Path(a.metricas) / "eventos.csv")
    sy = pd.read_csv(a.sinteticas or Path(cargar_rutas()["resultados_brutos"]) / "metricas" / "sinteticas.csv")

    # ---- metricas por serie: semillas promediadas (cada serie aporta un valor por metodo y metrica)
    por_serie = ms.groupby(["conjunto", "serie", "metodo"], as_index=False)[COLS].mean()
    var_semillas = ms.groupby(["conjunto", "serie", "metodo"])["vus_pr"].std().groupby(["conjunto", "metodo"]).mean()
    filas_res, f_fr, f_rg, f_pr = [], [], [], []
    for c, g in por_serie.groupby("conjunto"):
        for m, h in g.groupby("metodo"):
            filas_res.append({"conjunto": c, "metodo": m, "n_series": len(h),
                              **{f"{k}_media": h[k].mean() for k in COLS}, **{f"{k}_mediana": h[k].median() for k in COLS},
                              "vus_pr_desv_semillas": var_semillas.get((c, m), np.nan)})
        for metrica, signo in PRINCIPALES.items():
            res, n = comparar(g.pivot(index="serie", columns="metodo", values=metrica), signo)
            fr = res["friedman"]
            f_fr.append({"conjunto": c, "metrica": metrica, "N": n, "k": fr["k"], "chi2": fr["chi2"], "p_chi2": fr["p_chi2"],
                         "F_iman_davenport": fr["F"], "p_F": fr["p_F"], "dif_critica_nemenyi": res["cd"]})
            f_rg += [{"conjunto": c, "metrica": metrica, "metodo": m, "rango_medio": r} for m, r in res["rangos"].items()]
            f_pr += [{"conjunto": c, "metrica": metrica, **r} for r in res["pares"].to_dict("records")]
    pd.DataFrame(filas_res).to_csv(sal / "resumen_metodos.csv", index=False)
    pd.DataFrame(f_fr).to_csv(sal / "friedman.csv", index=False)
    pd.DataFrame(f_rg).to_csv(sal / "rangos.csv", index=False)
    pd.DataFrame(f_pr).to_csv(sal / "pares.csv", index=False)

    # ---- comportamiento temporal en anomalias reales (cada serie aporta la mediana de sus eventos detectados)
    ev["lat_min"] = ev["lat"] * ev["min_por_muestra"]
    ev["a_lb_min"] = ev["a_lb"] * ev["min_por_muestra"]
    filas_t = []
    for (c, m), h in ev.groupby(["conjunto", "metodo"]):
        ps = h.groupby("serie").agg(lat=("lat_min", "median"), a_lb=("a_lb_min", "median"))
        det = h["detectado"].mean()
        l, a_ = cuantiles(ps["lat"]), cuantiles(ps["a_lb"])
        filas_t.append({"conjunto": c, "metodo": m, "n_eventos": h["evento"].count() // max(1, h["semilla"].nunique()),
                        "tasa_deteccion": det, "lat_min_mediana": l[0], "lat_min_p25": l[1], "lat_min_p75": l[2],
                        "a_lb_min_mediana": a_[0], "a_lb_min_p25": a_[1], "a_lb_min_p75": a_[2],
                        "n_series_con_a_lb": int(ps["a_lb"].notna().sum())})
    pd.DataFrame(filas_t).to_csv(sal / "temporal.csv", index=False)

    # ---- anomalias inyectadas
    sy["min_por_muestra"] = sy["conjunto"].map(MIN_POR_MUESTRA)
    sy_c = sy.groupby(["conjunto", "serie", "metodo", "copia", "tipo", "subtipo"], dropna=False, as_index=False).agg(
        detectada=("detectada", "mean"), detectada_5=("detectada_5", "mean"), lat=("lat", "mean"), a_lb=("a_lb", "mean"),
        **{f"a_imp_{n}": (f"a_imp_{n}", "mean") for n in ("3", "4", "5")}, mpm=("min_por_muestra", "first"))
    filas_d, filas_f, filas_s = [], [], []
    for c, g in sy_c.groupby("conjunto"):
        for tipo, sub in TIPOS:
            gt = g[g["tipo"] == tipo] if sub is None else g[(g["tipo"] == tipo) & (g["subtipo"] == sub)]
            tasas = gt.groupby(["serie", "metodo"])[["detectada", "detectada_5"]].mean().reset_index()
            if tasas.empty:
                continue
            for m, h in tasas.groupby("metodo"):
                n_sp = gt[gt["metodo"] == m].groupby("serie").size()
                exitos = int(round((h.set_index("serie")["detectada"] * n_sp).sum()))
                lo, hi = intervalo_wilson(exitos, int(n_sp.sum()))
                bl, bh = remuestreo_series(h["detectada"].to_numpy())
                filas_d.append({"conjunto": c, "tipo": tipo, "subtipo": sub or "todos", "metodo": m, "n_series": len(h),
                                "n_anomalias": int(n_sp.sum()), "tasa": exitos / n_sp.sum(), "wilson_inf": lo, "wilson_sup": hi,
                                "remuestreo_inf": bl, "remuestreo_sup": bh, "tasa_5_por_dia": h["detectada_5"].mean()})
            res, n = comparar(tasas.pivot(index="serie", columns="metodo", values="detectada"), 1)
            fr = res["friedman"]
            filas_f.append({"conjunto": c, "tipo": tipo, "subtipo": sub or "todos", "N": n, "chi2": fr["chi2"],
                            "p_F": fr["p_F"], "dif_critica_nemenyi": res["cd"]})
            for m, h in gt.groupby("metodo"):
                d = h[h["detectada"] > 0]
                fila = {"conjunto": c, "tipo": tipo, "subtipo": sub or "todos", "metodo": m,
                        "lat_min_mediana": (d["lat"] * d["mpm"]).median(), "a_lb_min_mediana": (d["a_lb"] * d["mpm"]).median()}
                if tipo == "degradacion_gradual":
                    for n_ in ("3", "4", "5"):
                        x = d[f"a_imp_{n_}"] * d["mpm"]
                        fila[f"a_imp_{n_}_min_mediana"] = x.median()
                        fila[f"detectada_antes_impacto_{n_}"] = float((d[f"a_imp_{n_}"] > 0).mean()) if len(d) else np.nan
                    ok = d[["a_lb", "a_imp_4"]].dropna()
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        fila["spearman_a_lb_a_imp_4"] = float(stats.spearmanr(ok["a_lb"], ok["a_imp_4"]).statistic) if len(ok) > 2 else np.nan
                filas_s.append(fila)
    pd.DataFrame(filas_d).to_csv(sal / "sinteticas_deteccion.csv", index=False)
    pd.DataFrame(filas_f).to_csv(sal / "sinteticas_friedman.csv", index=False)
    pd.DataFrame(filas_s).to_csv(sal / "sinteticas_temporal.csv", index=False)

    print("Friedman con Iman-Davenport por conjunto y metrica:")
    print(pd.DataFrame(f_fr).round(4).to_string(index=False))
    print("\nRangos medios en VUS-PR (1 = mejor):")
    r = pd.DataFrame(f_rg)
    print(r[r["metrica"] == "vus_pr"].pivot(index="metodo", columns="conjunto", values="rango_medio").round(2).to_string())
    print("\nGuardado en", sal)


if __name__ == "__main__":
    main()
