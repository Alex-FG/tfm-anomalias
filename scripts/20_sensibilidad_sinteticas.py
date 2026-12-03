"""Revision 2, E5b: sensibilidad de la deteccion por tipo a la amplitud y a la duracion de las anomalias inyectadas.

Diseno pareado: en NAB y en SMD se generan las mismas 60 anomalias por serie del protocolo (misma semilla, posicion,
metricas, signo y sigma_loc) y se modifican solo su amplitud o su duracion (configs/revision_2.yaml):
control (sin cambios), amplitud a la mitad, amplitud al doble y duracion a la mitad. Cada metodo se ajusta una vez
con la configuracion elegida y la semilla 11, con el umbral de una falsa alerta por dia del protocolo. La condicion
de control reproduce la ejecucion original con la semilla 11, y la parte resumen lo comprueba.

Los resultados por serie van a <resultados_brutos>/revision2/sinteticas/ (reanudable).

Uso (NAB y SMD en paralelo con scripts/lanzar_revision2.py sinteticas; unos 60 minutos; cerrar VMware y Ollama):
    python scripts/20_sensibilidad_sinteticas.py --conjunto NAB
    python scripts/20_sensibilidad_sinteticas.py --parte resumen
"""
from tfm.entorno import fijar_un_hilo

fijar_un_hilo()

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from tfm.config import RAIZ, cargar_rutas, cargar_yaml
from tfm.detectores import crear
from tfm.estadistica import intervalo_wilson
from tfm.experimento import ajustar, escalar, especificaciones, preparar_copias, series_de
from tfm.revision2 import detectar_copias, modificar_spec, umbral_validacion

METODOS = ["linea_base", "isolation_forest", "extended_isolation_forest", "knn", "lof", "ocsvm", "pca", "autoencoder"]


def ejecutar(c, cfg, datos, rutas, rev, elegidas, base, limite):
    destino = base / c
    destino.mkdir(parents=True, exist_ok=True)
    for k, s in enumerate(series_de(c, rutas, cfg, datos)):
        if limite and k >= limite:
            break
        f = destino / f"{s.id:03d}.json"
        if f.exists():
            continue
        t = time.perf_counter()
        xs = escalar(s)
        specs = especificaciones(s, xs, cfg, s.te, cfg["semillas"]["generacion_anomalias"],
                                 cfg["anomalias_sinteticas"]["por_tipo_y_serie"])
        conds = {cd["nombre"]: [modificar_spec(sp, cd["amplitud"], cd["duracion"]) for sp in specs]
                 for cd in rev["condiciones"]}
        copias = {n: preparar_copias(xs, sps, s.w_eval) for n, sps in conds.items()}
        salida = {"serie": s.nombre, "conjunto": c, "id": s.id,
                  "specs": [{"tipo": sp["tipo"], "subtipo": sp["subtipo"]} for sp in specs], "metodos": {}}
        for cn, sps in conds.items():
            salida.setdefault("t_imp", {})[cn] = [sp["t_imp"] for sp in sps]
            salida.setdefault("t_ini", {})[cn] = [sp["t_ini"] for sp in sps]
        for m in METODOS:
            params = {} if m == "linea_base" else elegidas[c][m]["params"]
            w = params.get("w", 1)
            det = crear(m, params, cfg, rev["semilla_modelo"])
            ajustar(det, xs, w, s.tr)
            tau = umbral_validacion(det, s, xs, w)
            salida["metodos"][m] = {"tau": tau, "t_det": {cn: detectar_copias(det, xs, w, cp, tau)
                                                          for cn, cp in copias.items()}}
        f.write_text(json.dumps(salida), encoding="utf-8")
        print(f"[{c}] {s.id:03d}: {len(specs)} anomalias x {len(conds)} condiciones, {time.perf_counter() - t:.0f} s",
              flush=True)


def resumen(base, sal, rutas):
    sal.mkdir(parents=True, exist_ok=True)
    filas = []
    for c in ["NAB", "SMD"]:
        for f in sorted((base / c).glob("*.json")):
            r = json.loads(f.read_text(encoding="utf-8"))
            for m, v in r["metodos"].items():
                for cn, td in v["t_det"].items():
                    for k, t in enumerate(td):
                        sp = r["specs"][k]
                        filas.append({"conjunto": c, "serie": r["serie"], "metodo": m, "condicion": cn, "copia": k,
                                      "tipo": sp["tipo"], "subtipo": sp["subtipo"], "detectada": t is not None})
    df = pd.DataFrame(filas)
    agr = []
    for (c, cn, m, tp), g in df.groupby(["conjunto", "condicion", "metodo", "tipo"]):
        x, n = int(g["detectada"].sum()), len(g)
        lo, hi = intervalo_wilson(x, n)
        agr.append({"conjunto": c, "condicion": cn, "metodo": m, "tipo": tp, "n": n, "tasa": x / n, "ic_inf": lo,
                    "ic_sup": hi, "tasa_media_series": g.groupby("serie")["detectada"].mean().mean()})
    agr = pd.DataFrame(agr)
    agr.to_csv(sal / "deteccion.csv", index=False)
    # concordancia del orden de los metodos con el control (Spearman entre tasas por serie medias)
    from scipy.stats import spearmanr
    conc = []
    for (c, tp), g in agr.groupby(["conjunto", "tipo"]):
        ctrl = g[g["condicion"] == "control"].set_index("metodo")["tasa_media_series"]
        for cn, h in g.groupby("condicion"):
            if cn == "control":
                continue
            v = h.set_index("metodo")["tasa_media_series"].reindex(ctrl.index)
            rho = spearmanr(ctrl.to_numpy(), v.to_numpy()).statistic
            conc.append({"conjunto": c, "tipo": tp, "condicion": cn, "spearman_con_control": float(rho),
                         "mejor_control": ctrl.idxmax(), "mejor_condicion": v.idxmax()})
    pd.DataFrame(conc).to_csv(sal / "concordancia.csv", index=False)
    # comprobacion: el control reproduce la deteccion original con la semilla 11
    orig_p = Path(rutas["resultados_brutos"]) / "metricas" / "sinteticas.csv"
    if orig_p.exists():
        o = pd.read_csv(orig_p, usecols=["conjunto", "serie", "metodo", "semilla", "copia", "detectada"])
        o = o[o["semilla"] == 11]
        x = df[df["condicion"] == "control"].merge(o, on=["conjunto", "serie", "metodo", "copia"], suffixes=("", "_orig"))
        comp = pd.DataFrame([{"filas_comparadas": len(x), "distintas": int((x["detectada"] != x["detectada_orig"]).sum())}])
        comp.to_csv(sal / "comprobacion.csv", index=False)
        print("Comprobacion del control frente a la ejecucion original (semilla 11):")
        print(comp.to_string(index=False))
    pd.set_option("display.width", 220)
    print(agr.pivot_table(index=["conjunto", "tipo", "metodo"], columns="condicion", values="tasa").round(3).to_string())
    print(pd.DataFrame(conc).round(3).to_string(index=False))
    print("Guardado en", sal)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conjunto", default=None, choices=["NAB", "SMD"])
    ap.add_argument("--parte", default="ejecucion", choices=["ejecucion", "resumen"])
    ap.add_argument("--limite", type=int, default=0, help="solo las primeras N series (depuracion)")
    ap.add_argument("--brutos", default=None)
    ap.add_argument("--salida", default=str(RAIZ / "results" / "revision2" / "sinteticas"))
    a = ap.parse_args()
    cfg, datos, rutas = cargar_yaml("protocolo.yaml"), cargar_yaml("datos.yaml"), cargar_rutas()
    rev = cargar_yaml("revision_2.yaml")["sinteticas"]
    elegidas = json.loads((RAIZ / "results" / "seleccion" / "elegidas.json").read_text(encoding="utf-8"))
    base = Path(a.brutos or rutas["resultados_brutos"]) / "revision2" / "sinteticas"
    if a.parte == "resumen":
        resumen(base, Path(a.salida), rutas)
        return
    if not a.conjunto:
        raise SystemExit("Indica --conjunto NAB o SMD")
    ejecutar(a.conjunto, cfg, datos, rutas, rev, elegidas, base, a.limite)
    print(f"[{a.conjunto}] sensibilidad terminada", flush=True)


if __name__ == "__main__":
    main()
