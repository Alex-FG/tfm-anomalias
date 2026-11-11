"""Etapa 15: marco de seleccion (apartado 4.7) a partir de los resultados ya calculados.

No ejecuta ningun detector: lee results/metricas, results/coste y <resultados_brutos>/metricas/sinteticas.csv.
Escribe en results/marco/:
  limites.csv               estado de cada metodo frente a los limites, con factor 0,5, 1 y 2
  tabla.csv                 recomendacion por perfil con todas las series
  sensibilidad_margen.csv   recomendacion con margen 0,02 y 0,10
  sensibilidad_limites.csv  recomendacion con los limites a la mitad y al doble
  pareto.csv                metodos dominados en deteccion e inferencia por perfil
  validacion_particiones.csv, validacion_perfiles.csv, validacion_conjuntos.csv

Uso:
    python scripts/14_marco_seleccion.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from tfm.config import RAIZ, cargar_rutas, cargar_yaml
from tfm.marco import (GENERAL, METODOS, RECURSOS, TIPOS, DatosConjunto, aplicar_regla, coste_por_metrica, dominados,
                       estado_limites, resumir_validacion, tipos_de, validar)
from tfm.metricas import MIN_POR_MUESTRA

CONJUNTOS = ["NAB", "A1", "A3", "A4", "SMD"]


def preparar(c, ms, ev, sy, coste) -> DatosConjunto:
    por_serie = ms[ms["conjunto"] == c].groupby(["serie", "metodo"], as_index=False)[["vus_pr", "fa_dia"]].mean()
    metrica = {GENERAL: por_serie.pivot(index="serie", columns="metodo", values="vus_pr")[METODOS]}
    fa = por_serie.pivot(index="serie", columns="metodo", values="fa_dia")[METODOS]
    e = ev[ev["conjunto"] == c].copy()
    e["a_min"] = e["a_lb"] * e["min_por_muestra"]
    ant_g = e.groupby(["serie", "metodo"])["a_min"].median().unstack("metodo").reindex(index=fa.index, columns=METODOS)
    ant_g["linea_base"] = 0.0                       # la anticipacion de la linea base respecto a si misma es nula
    anticipacion = {GENERAL: ant_g}
    s = sy[sy["conjunto"] == c]
    if len(s):
        mpm = MIN_POR_MUESTRA[c]
        cols = {"detectada": ("detectada", "mean"), "a_lb": ("a_lb", "mean"), "a_imp_4": ("a_imp_4", "mean")}
        co = s.groupby(["serie", "metodo", "copia", "tipo"], as_index=False).agg(**cols)
        for t in TIPOS:
            g = co[co["tipo"] == t]
            metrica[t] = g.groupby(["serie", "metodo"])["detectada"].mean().unstack("metodo")[METODOS]
            col = "a_imp_4" if t == "degradacion_gradual" else "a_lb"
            d = g[g["detectada"] > 0]
            a = (d.groupby(["serie", "metodo"])[col].median() * mpm).unstack("metodo").reindex(index=metrica[t].index, columns=METODOS)
            if col == "a_lb":
                a["linea_base"] = 0.0
            anticipacion[t] = a
    return DatosConjunto(c, metrica, anticipacion, fa, coste_por_metrica(coste[coste["conjunto"] == c]), sorted(fa.index))


def fila_regla(c, r, extra=None):
    return {"conjunto": c, "tipo": r["tipo"], "recursos": r["recursos"], "n_series": r["n_series"], "mejor": r["mejor"],
            "media_mejor": r["medias"][r["mejor"]], "equivalentes": ";".join(r["equivalentes"]), "recomendado": r["recomendado"],
            "media_recomendado": r["medias"][r["recomendado"]], "anticipacion_recomendado": r["anticipacion"].get(r["recomendado"], np.nan),
            "fa_dia_recomendado": r["fa_dia"].get(r["recomendado"], np.nan), "alternativa": r["alternativa"], **(extra or {})}


def ejecutar(ms, ev, sy, coste, cfg, sal: Path, semilla: int) -> None:
    sal.mkdir(parents=True, exist_ok=True)
    limites = cfg["limites_por_metrica"]
    f_lim, f_tab, f_mar, f_sen, f_par, val = [], [], [], [], [], []
    for c in CONJUNTOS:
        d = preparar(c, ms, ev, sy, coste)
        for factor in [1.0] + cfg["sensibilidad_limites"]:
            est = estado_limites(d.coste, limites, factor)
            for m in METODOS:
                f_lim.append({"conjunto": c, "metodo": m, "factor": factor, **d.coste.loc[m].to_dict(),
                              **{f"cumple_{k}": bool(v) for k, v in est.loc[m].items()}})
        for t in tipos_de(d):
            for rec in RECURSOS:
                r = aplicar_regla(d, t, rec, d.series, limites)
                f_tab.append(fila_regla(c, r))
                dom = dominados(r["medias"], d.coste["inferencia_ms_ventana"], r["factibles"])
                f_par.append({"conjunto": c, "tipo": t, "recursos": rec, "dominados": ";".join(sorted(dom)),
                              "recomendado": r["recomendado"], "recomendado_dominado": r["recomendado"] in dom})
                for mg in cfg["sensibilidad_margen"]:
                    x = aplicar_regla(d, t, rec, d.series, limites, margen=mg)
                    f_mar.append({"conjunto": c, "tipo": t, "recursos": rec, "margen": mg, "recomendado": x["recomendado"],
                                  "cambia": x["recomendado"] != r["recomendado"]})
                if rec == "limitados":
                    for factor in cfg["sensibilidad_limites"]:
                        x = aplicar_regla(d, t, rec, d.series, limites, factor=factor)
                        f_sen.append({"conjunto": c, "tipo": t, "factor": factor, "recomendado": x["recomendado"],
                                      "cambia": x["recomendado"] != r["recomendado"]})
        val.append(validar(d, limites, cfg["validacion_cruzada_particiones"], semilla))
    v = pd.concat(val, ignore_index=True)
    p, cj = resumir_validacion(v, cfg["estabilidad"]["particiones_iguales"], cfg["estabilidad"]["perfiles_minimos"])
    for nombre, filas in [("limites", f_lim), ("tabla", f_tab), ("sensibilidad_margen", f_mar),
                          ("sensibilidad_limites", f_sen), ("pareto", f_par)]:
        pd.DataFrame(filas).to_csv(sal / f"{nombre}.csv", index=False)
    v.to_csv(sal / "validacion_particiones.csv", index=False)
    p.to_csv(sal / "validacion_perfiles.csv", index=False)
    cj.to_csv(sal / "validacion_conjuntos.csv", index=False)
    print(pd.DataFrame(f_tab)[["conjunto", "tipo", "recursos", "mejor", "recomendado", "alternativa"]].to_string(index=False))
    print("\nValidacion por conjunto:")
    print(cj.round(4).to_string(index=False))
    print("\nGuardado en", sal)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metricas", default=str(RAIZ / "results" / "metricas"))
    ap.add_argument("--coste", default=str(RAIZ / "results" / "coste" / "coste.csv"))
    ap.add_argument("--sinteticas", default=None)
    ap.add_argument("--salida", default=str(RAIZ / "results" / "marco"))
    a = ap.parse_args()
    cfg = cargar_yaml("protocolo.yaml")
    ms = pd.read_csv(Path(a.metricas) / "metricas_serie.csv")
    ev = pd.read_csv(Path(a.metricas) / "eventos.csv")
    sy = pd.read_csv(a.sinteticas or Path(cargar_rutas()["resultados_brutos"]) / "metricas" / "sinteticas.csv")
    ejecutar(ms, ev, sy, pd.read_csv(a.coste), cfg["regla_decision"], Path(a.salida), cfg["semillas"]["generacion_anomalias"])


if __name__ == "__main__":
    main()
