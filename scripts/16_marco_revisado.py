"""Revision 2, E1: regla de decision revisada y su validacion cruzada por series (analisis posterior al protocolo).

Cambios respecto al apartado 4.7 (decisiones D21 y D23, configs/revision_2.yaml):
  - la equivalencia con el mejor se demuestra con una prueba de no inferioridad con margen 0,05
    (remuestreo pareado de series y correccion de Holm), y no con la falta de significacion;
  - se quitan los metodos dominados en deteccion media e inferencia antes del desempate;
  - el desempate usa la fraccion de muestras en falsa alerta en lugar de las falsas alertas por dia.
El resto (limites, perfiles, oraculo, mejor metodo individual, particiones y criterios) es el del protocolo-v1.
No ejecuta ningun detector: lee results/metricas, results/coste y <resultados_brutos>/metricas/sinteticas.csv.

Escribe en results/revision2/marco/ (o en --salida):
  tabla.csv, no_inferioridad.csv, sensibilidad_margen.csv, sensibilidad_limites.csv,
  validacion_particiones.csv, validacion_perfiles.csv, validacion_conjuntos.csv y comparacion_v1.csv

Uso (menos de 5 minutos, sin cerrar aplicaciones):
    python scripts/16_marco_revisado.py
    python scripts/16_marco_revisado.py --coste results/revision2/coste/coste.csv --salida results/revision2/marco_coste_ampliado
    python scripts/16_marco_revisado.py --exceso results/revision2/fondo/por_serie.csv --salida results/revision2/marco_exceso
La ultima es una sensibilidad: en los perfiles por tipo sustituye la tasa de deteccion por su exceso sobre las alertas
de fondo (scripts/25_deteccion_de_fondo.py).
"""
import argparse
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from tfm.config import RAIZ, cargar_rutas, cargar_yaml
from tfm.marco import (GENERAL, METODOS, RECURSOS, TIPOS, DatosConjunto, aplicar_regla_revisada, coste_por_metrica,
                       resumir_validacion, tipos_de, validar)
from tfm.metricas import MIN_POR_MUESTRA

CONJUNTOS = ["NAB", "A1", "A3", "A4", "SMD"]


def preparar(c, ms, ev, sy, coste, exceso=None) -> DatosConjunto:
    """Igual que scripts/14_marco_seleccion.py, con la fraccion de muestras en falsa alerta por serie.

    exceso: si se indica (E9), la metrica de los perfiles por tipo es el exceso de deteccion sobre las alertas de fondo.
    """
    por_serie = ms[ms["conjunto"] == c].groupby(["serie", "metodo"], as_index=False)[
        ["vus_pr", "fa_dia", "alertas_muestra"]].mean()
    metrica = {GENERAL: por_serie.pivot(index="serie", columns="metodo", values="vus_pr")[METODOS]}
    fa = por_serie.pivot(index="serie", columns="metodo", values="fa_dia")[METODOS]
    ta = por_serie.pivot(index="serie", columns="metodo", values="alertas_muestra")[METODOS]
    e = ev[ev["conjunto"] == c].copy()
    e["a_min"] = e["a_lb"] * e["min_por_muestra"]
    ant_g = e.groupby(["serie", "metodo"])["a_min"].median().unstack("metodo").reindex(index=fa.index, columns=METODOS)
    ant_g["linea_base"] = 0.0
    anticipacion = {GENERAL: ant_g}
    s = sy[sy["conjunto"] == c]
    if len(s):
        mpm = MIN_POR_MUESTRA[c]
        cols = {"detectada": ("detectada", "mean"), "a_lb": ("a_lb", "mean"), "a_imp_4": ("a_imp_4", "mean")}
        co = s.groupby(["serie", "metodo", "copia", "tipo"], as_index=False).agg(**cols)
        for t in TIPOS:
            g = co[co["tipo"] == t]
            metrica[t] = g.groupby(["serie", "metodo"])["detectada"].mean().unstack("metodo")[METODOS]
            if exceso is not None:
                x = exceso[(exceso["conjunto"] == c) & (exceso["tipo"] == t)]
                metrica[t] = x.pivot(index="serie", columns="metodo", values="exceso")[METODOS]
            col = "a_imp_4" if t == "degradacion_gradual" else "a_lb"
            d = g[g["detectada"] > 0]
            a = (d.groupby(["serie", "metodo"])[col].median() * mpm).unstack("metodo").reindex(
                index=metrica[t].index, columns=METODOS)
            if col == "a_lb":
                a["linea_base"] = 0.0
            anticipacion[t] = a
    return DatosConjunto(c, metrica, anticipacion, fa, coste_por_metrica(coste[coste["conjunto"] == c]),
                         sorted(fa.index), ta)


def fila(c, r, extra=None):
    m = r["medias"]
    return {"conjunto": c, "tipo": r["tipo"], "recursos": r["recursos"], "n_series": r["n_series"],
            "mejor": r["mejor"], "media_mejor": m[r["mejor"]], "equivalentes": ";".join(r["equivalentes"]),
            "dominados": ";".join(r["dominados"]), "candidatos": ";".join(r["candidatos"]),
            "recomendado": r["recomendado"], "media_recomendado": m[r["recomendado"]],
            "anticipacion_recomendado": r["anticipacion"].get(r["recomendado"], np.nan),
            "fraccion_falsa_alerta_recomendado": r["tiempo_alerta"].get(r["recomendado"], np.nan),
            "fa_dia_recomendado": r["fa_dia"].get(r["recomendado"], np.nan),
            "recomendado_dominado": r["recomendado"] in r["dominados"], "alternativa": r["alternativa"],
            **(extra or {})}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metricas", default=str(RAIZ / "results" / "metricas"))
    ap.add_argument("--coste", default=str(RAIZ / "results" / "coste" / "coste.csv"))
    ap.add_argument("--sinteticas", default=None)
    ap.add_argument("--v1", default=str(RAIZ / "results" / "marco"))
    ap.add_argument("--salida", default=str(RAIZ / "results" / "revision2" / "marco"))
    ap.add_argument("--exceso", default=None, help="por_serie.csv de E9: exceso sobre el fondo en los perfiles por tipo")
    ap.add_argument("--replicas", type=int, default=None, help="solo para depurar")
    a = ap.parse_args()
    t0 = time.perf_counter()
    cfg = cargar_yaml("protocolo.yaml")["regla_decision"]
    rev = cargar_yaml("revision_2.yaml")["regla_revisada"]
    ms = pd.read_csv(Path(a.metricas) / "metricas_serie.csv")
    ev = pd.read_csv(Path(a.metricas) / "eventos.csv")
    sy = pd.read_csv(a.sinteticas or Path(cargar_rutas()["resultados_brutos"]) / "metricas" / "sinteticas.csv")
    coste = pd.read_csv(a.coste)
    exceso = pd.read_csv(a.exceso) if a.exceso else None
    limites, margen = cfg["limites_por_metrica"], rev["margen_no_inferioridad"]
    replicas, semilla = a.replicas or rev["replicas_remuestreo"], rev["semilla_remuestreo"]
    regla = partial(aplicar_regla_revisada, replicas=replicas, semilla=semilla)
    sal = Path(a.salida)
    sal.mkdir(parents=True, exist_ok=True)

    f_tab, f_ni, f_mar, f_sen, val = [], [], [], [], []
    for c in CONJUNTOS:
        d = preparar(c, ms, ev, sy, coste, exceso)
        for t in tipos_de(d):
            for rec in RECURSOS:
                r = regla(d, t, rec, d.series, limites, margen)
                f_tab.append(fila(c, r))
                ni = r["no_inferioridad"].copy()
                ni.insert(0, "recursos", rec)
                ni.insert(0, "tipo", t)
                ni.insert(0, "conjunto", c)
                ni["mejor"] = r["mejor"]
                ni["media_metodo"] = ni["metodo"].map(r["medias"])
                f_ni.append(ni)
                for mg in rev["sensibilidad_margen"]:
                    x = regla(d, t, rec, d.series, limites, mg)
                    f_mar.append({"conjunto": c, "tipo": t, "recursos": rec, "margen": mg, "recomendado": x["recomendado"],
                                  "n_equivalentes": len(x["equivalentes"]), "cambia": x["recomendado"] != r["recomendado"]})
                if rec == "limitados":
                    for factor in cfg["sensibilidad_limites"]:
                        x = regla(d, t, rec, d.series, limites, margen, factor)
                        f_sen.append({"conjunto": c, "tipo": t, "factor": factor, "recomendado": x["recomendado"],
                                      "cambia": x["recomendado"] != r["recomendado"]})
        val.append(validar(d, limites, cfg["validacion_cruzada_particiones"],
                           cargar_yaml("protocolo.yaml")["semillas"]["generacion_anomalias"], margen, regla=regla))
        print(f"[{c}] hecho, {time.perf_counter() - t0:.0f} s", flush=True)

    v = pd.concat(val, ignore_index=True)
    p, cj = resumir_validacion(v, cfg["estabilidad"]["particiones_iguales"], cfg["estabilidad"]["perfiles_minimos"])
    tab = pd.DataFrame(f_tab)
    tab.to_csv(sal / "tabla.csv", index=False)
    pd.concat(f_ni, ignore_index=True).to_csv(sal / "no_inferioridad.csv", index=False)
    pd.DataFrame(f_mar).to_csv(sal / "sensibilidad_margen.csv", index=False)
    pd.DataFrame(f_sen).to_csv(sal / "sensibilidad_limites.csv", index=False)
    v.to_csv(sal / "validacion_particiones.csv", index=False)
    p.to_csv(sal / "validacion_perfiles.csv", index=False)
    cj.to_csv(sal / "validacion_conjuntos.csv", index=False)

    # comparacion con la regla del protocolo-v1 (results/marco)
    v1 = Path(a.v1)
    if (v1 / "validacion_conjuntos.csv").exists():
        c1 = pd.read_csv(v1 / "validacion_conjuntos.csv").set_index("conjunto")
        t1 = pd.read_csv(v1 / "tabla.csv").set_index(["conjunto", "tipo", "recursos"])["recomendado"]
        comp = cj.set_index("conjunto")[["perdida_marco", "perdida_unico", "fraccion_estable", "valido"]].join(
            c1[["perdida_marco", "fraccion_estable", "valido"]], rsuffix="_v1")
        comp["perfiles_que_cambian"] = [
            int((tab.set_index(["conjunto", "tipo", "recursos"])["recomendado"].loc[k] != t1.loc[k]).sum())
            for k in comp.index]
        comp.to_csv(sal / "comparacion_v1.csv")
        print("\nComparacion con la regla del protocolo-v1:")
        print(comp.round(4).to_string())
    print("\nRecomendacion por perfil (regla revisada):")
    print(tab[["conjunto", "tipo", "recursos", "mejor", "equivalentes", "recomendado", "recomendado_dominado"]]
          .to_string(index=False))
    print("\nValidacion por conjunto (regla revisada):")
    print(cj.round(4).to_string(index=False))
    print(f"\nGuardado en {sal} ({time.perf_counter() - t0:.0f} s)")


if __name__ == "__main__":
    main()
