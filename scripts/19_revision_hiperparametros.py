"""Revision 2, E4: comprueba si la preferencia por la ventana maxima es una ventaja real o un efecto del procedimiento.

Tres partes, por conjunto:
  validacion  Para cada metodo, con el resto de hiperparametros en el valor elegido, barre la rejilla de ventanas y
              anade un paso fuera de cada borde de la rejilla (configs/revision_2.yaml). En cada configuracion calcula el
              AUC-PR de las mismas copias de validacion de la seleccion con dos etiquetados: con el margen posterior de
              w_eval del protocolo y sin el. Solo usa el tramo de validacion.
  prueba      Diagnostico posterior, que no cambia ninguna eleccion: VUS-PR y AUC-PR en el tramo de prueba, con las
              etiquetas reales, para cada longitud de ventana con el resto de hiperparametros elegido y la semilla 11.
  resumen     Junta los resultados en results/revision2/hiperparametros/ y comprueba que la configuracion elegida
              reproduce el AUC-PR de la seleccion original y el VUS-PR de la ejecucion original (semilla 11).

Los resultados por serie van a <resultados_brutos>/revision2/hiperparametros/ y el script es reanudable.

Uso (todos los conjuntos y las dos partes en paralelo con scripts/lanzar_revision2.py hiperparametros;
unos 70 a 90 minutos; cerrar VMware y Ollama):
    python scripts/19_revision_hiperparametros.py --conjunto NAB --parte validacion
    python scripts/19_revision_hiperparametros.py --conjunto NAB --parte prueba
    python scripts/19_revision_hiperparametros.py --parte resumen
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
from tfm.experimento import CLAVE_CONJUNTO, ajustar, escalar, especificaciones, preparar_copias, puntuar_rango, series_de
from tfm.metricas import metricas_ranking
from tfm.revision2 import configuraciones_revision, evaluar_con_etiquetados

CONJUNTOS = ["NAB", "A1", "A3", "A4", "SMD"]
METODOS = ["isolation_forest", "extended_isolation_forest", "knn", "lof", "ocsvm", "pca", "autoencoder"]


def parte_validacion(c, cfg, datos, rutas, rev, elegidas, base, limite):
    clave = CLAVE_CONJUNTO[c]
    destino = base / "validacion" / c
    destino.mkdir(parents=True, exist_ok=True)
    for k, s in enumerate(series_de(c, rutas, cfg, datos)):
        if limite and k >= limite:
            break
        f = destino / f"{s.id:03d}.json"
        if f.exists():
            continue
        t = time.perf_counter()
        xs = escalar(s)
        specs = especificaciones(s, xs, cfg, s.va, cfg["semillas"]["generacion_anomalias"] + 1_000_000,
                                 cfg["hiperparametros"]["copias_validacion_por_tipo_y_serie"])
        copias = preparar_copias(xs, specs, s.w_eval)
        filas = []
        for m in METODOS:
            for conf in configuraciones_revision(elegidas[c][m]["params"], cfg["rejilla_ventana"][clave],
                                                 rev["extension"].get(m, {})):
                r = evaluar_con_etiquetados(s, xs, m, conf["params"], copias, cfg, rev["semilla_modelo"])
                filas.append({"metodo": m, "params": conf["params"], "origen": conf["origen"],
                              "elegida": conf["params"] == elegidas[c][m]["params"], **r})
        f.write_text(json.dumps({"serie": s.nombre, "conjunto": c, "id": s.id, "filas": filas}), encoding="utf-8")
        print(f"[{c}] validacion {s.id:03d}: {len(filas)} configuraciones, {time.perf_counter() - t:.0f} s", flush=True)


def parte_prueba(c, cfg, datos, rutas, rev, elegidas, base, limite):
    clave = CLAVE_CONJUNTO[c]
    destino = base / "prueba" / c
    destino.mkdir(parents=True, exist_ok=True)
    for k, s in enumerate(series_de(c, rutas, cfg, datos)):
        if limite and k >= limite:
            break
        f = destino / f"{s.id:03d}.json"
        if f.exists():
            continue
        a, b = s.te
        y = s.etiqueta[a:b]
        if y.sum() == 0:                       # sin anomalias en prueba: no hay metricas de ranking
            f.write_text(json.dumps({"serie": s.nombre, "conjunto": c, "id": s.id, "filas": []}), encoding="utf-8")
            continue
        t = time.perf_counter()
        xs = escalar(s)
        filas = []
        for m in METODOS:
            for w in cfg["rejilla_ventana"][clave]:
                params = {**elegidas[c][m]["params"], "w": w}
                det = crear(m, params, cfg, rev["semilla_prueba"])
                ajustar(det, xs, w, s.tr)
                sc = puntuar_rango(det, xs, w, a, b)
                filas.append({"metodo": m, "w": w, "elegida": params == elegidas[c][m]["params"],
                              **metricas_ranking(sc, y, s.w_eval, True)})
        f.write_text(json.dumps({"serie": s.nombre, "conjunto": c, "id": s.id, "filas": filas}), encoding="utf-8")
        print(f"[{c}] prueba {s.id:03d}: {time.perf_counter() - t:.0f} s", flush=True)


def parte_resumen(base, sal, elegidas, rutas):
    sal.mkdir(parents=True, exist_ok=True)
    val, pru = [], []
    for c in CONJUNTOS:
        for f in sorted((base / "validacion" / c).glob("*.json")):
            r = json.loads(f.read_text(encoding="utf-8"))
            for x in r["filas"]:
                val.append({"conjunto": c, "serie": r["serie"], "metodo": x["metodo"], "origen": x["origen"],
                            "params": json.dumps(x["params"], sort_keys=True), "w": x["params"].get("w"),
                            "elegida": x["elegida"], "ap_con_margen": np.nanmean(np.array(x["ap_con_margen"], dtype=float)),
                            "ap_sin_margen": np.nanmean(np.array(x["ap_sin_margen"], dtype=float))})
        for f in sorted((base / "prueba" / c).glob("*.json")):
            r = json.loads(f.read_text(encoding="utf-8"))
            for x in r["filas"]:
                pru.append({"conjunto": c, "serie": r["serie"], **{k: x[k] for k in ("metodo", "w", "elegida", "vus_pr",
                                                                                      "auc_pr", "auc_roc")}})
    V, P = pd.DataFrame(val), pd.DataFrame(pru)
    # media por serie y despues entre series, como la seleccion del protocolo
    agr = V.groupby(["conjunto", "metodo", "origen", "params", "w", "elegida"], as_index=False)[
        ["ap_con_margen", "ap_sin_margen"]].mean()
    ventana = agr[agr["origen"] == "ventana"].copy()
    for col in ("ap_con_margen", "ap_sin_margen"):
        mx = ventana.groupby(["conjunto", "metodo"])[col].transform("max")
        ventana[f"mejor_{col}"] = ventana[col] == mx
    ventana.to_csv(sal / "validacion_ventana.csv", index=False)
    elegida = agr[agr["elegida"]].set_index(["conjunto", "metodo"])["ap_con_margen"]
    bordes = agr[agr["origen"] != "ventana"].copy()
    bordes["dif_frente_a_elegida"] = bordes["ap_con_margen"] - bordes.set_index(["conjunto", "metodo"]).index.map(elegida)
    bordes.to_csv(sal / "validacion_bordes.csv", index=False)
    pv = P.groupby(["conjunto", "metodo", "w", "elegida"], as_index=False)[["vus_pr", "auc_pr", "auc_roc"]].mean()
    for col in ("vus_pr", "auc_pr"):
        pv[f"mejor_{col}"] = pv[col] == pv.groupby(["conjunto", "metodo"])[col].transform("max")
    pv["n_series"] = P.groupby(["conjunto", "metodo", "w"])["serie"].nunique().reindex(
        pd.MultiIndex.from_frame(pv[["conjunto", "metodo", "w"]])).to_numpy()
    pv.to_csv(sal / "prueba_ventana.csv", index=False)

    # comprobaciones de reproducibilidad
    comp = []
    for c in CONJUNTOS:
        cfgs = pd.read_csv(RAIZ / "results" / "seleccion" / f"{c}_configuraciones.csv")
        for m in METODOS:
            orig = cfgs[(cfgs["metodo"] == m) & (cfgs["config"] == elegidas[c][m]["config"])]["ap_medio"]
            nuevo = elegida.get((c, m), np.nan)
            comp.append({"conjunto": c, "metodo": m, "comprobacion": "ap_validacion_elegida",
                         "original": float(orig.iloc[0]) if len(orig) else np.nan, "repetido": float(nuevo)})
    ms_path = RAIZ / "results" / "metricas" / "metricas_serie.csv"
    if ms_path.exists() and len(P):
        ms = pd.read_csv(ms_path)
        ms = ms[ms["semilla"] == 11].groupby(["conjunto", "metodo"])["vus_pr"].mean()
        el = P[P["elegida"]].groupby(["conjunto", "metodo"])["vus_pr"].mean()
        for (c, m), v in el.items():
            comp.append({"conjunto": c, "metodo": m, "comprobacion": "vus_pr_prueba_elegida_semilla_11",
                         "original": float(ms.get((c, m), np.nan)), "repetido": float(v)})
    comp = pd.DataFrame(comp)
    comp["diferencia"] = comp["repetido"] - comp["original"]
    comp.to_csv(sal / "comprobacion.csv", index=False)
    pd.set_option("display.width", 220)
    print("AUC-PR de validacion por ventana (con y sin margen):")
    print(ventana.pivot_table(index=["conjunto", "metodo"], columns="w", values=["ap_con_margen", "ap_sin_margen"])
          .round(3).to_string())
    print("\nVUS-PR de prueba por ventana (diagnostico, semilla 11):")
    print(pv.pivot_table(index=["conjunto", "metodo"], columns="w", values="vus_pr").round(3).to_string())
    print("\nMayor diferencia en las comprobaciones de reproducibilidad:", float(comp["diferencia"].abs().max()))
    print("Guardado en", sal)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conjunto", default=None)
    ap.add_argument("--parte", required=True, choices=["validacion", "prueba", "resumen"])
    ap.add_argument("--limite", type=int, default=0, help="solo las primeras N series (depuracion)")
    ap.add_argument("--brutos", default=None, help="carpeta de resultados brutos (por defecto, la de rutas.local.yaml)")
    ap.add_argument("--salida", default=str(RAIZ / "results" / "revision2" / "hiperparametros"))
    a = ap.parse_args()
    cfg, datos, rutas = cargar_yaml("protocolo.yaml"), cargar_yaml("datos.yaml"), cargar_rutas()
    rev = cargar_yaml("revision_2.yaml")["hiperparametros"]
    elegidas = json.loads((RAIZ / "results" / "seleccion" / "elegidas.json").read_text(encoding="utf-8"))
    base = Path(a.brutos or rutas["resultados_brutos"]) / "revision2" / "hiperparametros"
    if a.parte == "resumen":
        parte_resumen(base, Path(a.salida), elegidas, rutas)
        return
    if a.conjunto not in CONJUNTOS:
        raise SystemExit("Indica --conjunto NAB, A1, A3, A4 o SMD")
    (parte_validacion if a.parte == "validacion" else parte_prueba)(a.conjunto, cfg, datos, rutas, rev, elegidas, base,
                                                                    a.limite)
    print(f"[{a.conjunto}] {a.parte} terminada", flush=True)


if __name__ == "__main__":
    main()
