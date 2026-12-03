"""Revision 2, E3: sensibilidad del agrupamiento de alertas y duracion de las falsas alertas.

Lee las puntuaciones de prueba guardadas por scripts/08_ejecutar_prueba.py (no ejecuta ningun modelo) y, con el
umbral de una falsa alerta por dia del protocolo, recalcula las falsas alertas por dia uniendo alertas separadas
por 0 (solo contiguas), w_eval/2, w_eval (protocolo) y 2 w_eval muestras. Anade la duracion de cada evento falso,
los minutos en falsa alerta por dia y las notificaciones por dia si un evento abierto se reenvia cada 4 h
(repeat_interval por defecto de Prometheus Alertmanager). Comprueba que con w_eval reproduce results/metricas.

Escribe en results/revision2/alertas/: agrupamiento.csv, duracion.csv y comprobacion.csv.

Uso (10 a 20 minutos, sin cerrar aplicaciones):
    python scripts/17_alertas_agrupamiento.py
"""
from tfm.entorno import fijar_un_hilo

fijar_un_hilo()

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from tfm.config import RAIZ, cargar_rutas, cargar_yaml
from tfm.experimento import series_de
from tfm.metricas import MIN_POR_MUESTRA
from tfm.revision2 import analizar_alertas

CONJUNTOS = ["NAB", "A1", "A3", "A4", "SMD"]


def eventos_prueba(s) -> list:
    a, _ = s.te
    return [{"ini": e["ini"] - a, "fin": e["fin"] - a, "ref": e["ref"] - a} for e in s.eventos if e["ini"] >= a]


def trabajar(ruta: Path, eventos: list, factores, reenvio: float) -> list:
    r = joblib.load(ruta)
    mpm = MIN_POR_MUESTRA[r["conjunto"]]
    filas = []
    for v in r["metodos"].values():
        alerta = np.asarray(v["s_test"], dtype=float) > v["tau"]
        for f in analizar_alertas(alerta, eventos, r["w_eval"], r["m_d"], factores, mpm, reenvio):
            filas.append({"conjunto": r["conjunto"], "serie": r["serie"], "metodo": v["metodo"], "semilla": v["semilla"],
                          **f})
    return filas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conjuntos", default=",".join(CONJUNTOS))
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--entrada", default=None, help="carpeta de resultados brutos")
    ap.add_argument("--metricas", default=str(RAIZ / "results" / "metricas" / "metricas_serie.csv"))
    ap.add_argument("--salida", default=str(RAIZ / "results" / "revision2" / "alertas"))
    a = ap.parse_args()
    cfg, datos, rutas = cargar_yaml("protocolo.yaml"), cargar_yaml("datos.yaml"), cargar_rutas()
    rev = cargar_yaml("revision_2.yaml")["alertas"]
    base = Path(a.entrada or rutas["resultados_brutos"])
    sal = Path(a.salida)
    sal.mkdir(parents=True, exist_ok=True)
    filas = []
    for c in a.conjuntos.split(","):
        t0 = time.perf_counter()
        tareas = [(base / "prueba" / c / f"{s.id:03d}.joblib", eventos_prueba(s)) for s in series_de(c, rutas, cfg, datos)]
        tareas = [t for t in tareas if t[0].exists()]
        for res in Parallel(n_jobs=a.n_jobs)(delayed(trabajar)(r, e, rev["separaciones_w_eval"], rev["reenvio_minutos"])
                                             for r, e in tareas):
            filas += res
        print(f"[{c}] {len(tareas)} series, {time.perf_counter() - t0:.0f} s", flush=True)
    df = pd.DataFrame(filas)

    # por serie: media entre semillas; despues, media entre series (como la Tabla 17)
    num = ["n_fa", "fa_dia", "notificaciones_dia", "fraccion_falsa_alerta", "minutos_falsa_alerta_dia"]
    por_serie = df.groupby(["conjunto", "serie", "metodo", "factor", "separacion_muestras"], as_index=False)[num].mean()
    agr = por_serie.groupby(["conjunto", "metodo", "factor"], as_index=False).agg(
        separacion_muestras=("separacion_muestras", "median"), fa_dia=("fa_dia", "mean"),
        notificaciones_dia=("notificaciones_dia", "mean"), n_series=("serie", "nunique"))
    agr.to_csv(sal / "agrupamiento.csv", index=False)

    # duracion de los eventos falsos con la separacion del protocolo (factor 1), semilla 11
    d1 = df[(df["factor"] == 1) & (df["semilla"] == 11)]
    dur = []
    for (c, m), g in d1.groupby(["conjunto", "metodo"]):
        todas = np.concatenate([np.asarray(x, dtype=float) for x in g["duraciones_min"]]) if len(g) else np.array([])
        ps = por_serie[(por_serie["conjunto"] == c) & (por_serie["metodo"] == m) & (por_serie["factor"] == 1)]
        dur.append({"conjunto": c, "metodo": m, "n_eventos_falsos": len(todas),
                    "duracion_mediana_min": float(np.median(todas)) if len(todas) else np.nan,
                    "duracion_p90_min": float(np.quantile(todas, 0.9)) if len(todas) else np.nan,
                    "duracion_max_min": float(todas.max()) if len(todas) else np.nan,
                    "fraccion_falsa_alerta": ps["fraccion_falsa_alerta"].mean(),
                    "minutos_falsa_alerta_dia": ps["minutos_falsa_alerta_dia"].mean(),
                    "fa_dia": ps["fa_dia"].mean(), "notificaciones_dia": ps["notificaciones_dia"].mean()})
    pd.DataFrame(dur).to_csv(sal / "duracion.csv", index=False)

    # comprobacion: con la separacion w_eval se reproducen las falsas alertas de results/metricas
    comp = []
    if Path(a.metricas).exists():
        ms = pd.read_csv(a.metricas)[["conjunto", "serie", "metodo", "semilla", "n_fa", "alertas_muestra"]]
        x = df[df["factor"] == 1].merge(ms, on=["conjunto", "serie", "metodo", "semilla"], suffixes=("", "_v1"))
        comp = pd.DataFrame([{"filas_comparadas": len(x), "n_fa_distintos": int((x["n_fa"] != x["n_fa_v1"]).sum()),
                              "max_dif_fraccion": float((x["fraccion_falsa_alerta"] - x["alertas_muestra"]).abs().max())}])
        comp.to_csv(sal / "comprobacion.csv", index=False)
        print("\nComprobacion frente a results/metricas:")
        print(comp.to_string(index=False))
    pd.set_option("display.width", 200)
    print("\nFalsas alertas por dia segun la separacion (multiplos de w_eval):")
    print(agr.pivot_table(index=["conjunto", "metodo"], columns="factor", values="fa_dia").round(3).to_string())
    print("\nDuracion de las falsas alertas (separacion w_eval):")
    print(pd.DataFrame(dur).round(2).to_string(index=False))
    print("\nGuardado en", sal)


if __name__ == "__main__":
    main()
