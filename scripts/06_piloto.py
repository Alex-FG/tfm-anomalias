"""Etapa 7: piloto cronometrado, solo con el tramo de validacion.

Ejecuta cada metodo sobre pocas series y pocas configuraciones, mide tiempos y estima las
horas de la seleccion de hiperparametros y de la ejecucion en prueba de cada conjunto.
No mira el tramo de prueba salvo para cronometrar la puntuacion; no calcula ninguna metrica
de prueba y no cambia ningun parametro del protocolo. Si falla, se corrige el codigo, no el protocolo.

Uso:
    python scripts/06_piloto.py                      (NAB, A1 y un servidor de SMD)
    python scripts/06_piloto.py --conjuntos NAB --series 3 --max-configs 12
"""
from tfm.entorno import fijar_un_hilo

fijar_un_hilo()      # debe ir antes de importar numpy, scikit-learn o TensorFlow

import argparse
import time

import numpy as np
import pandas as pd

from tfm.config import RAIZ, cargar_rutas, cargar_yaml
from tfm.experimento import (escalar, especificaciones, evaluar_configuracion, preparar_copias,
                             puntuar_rango, series_nab, series_smd, series_yahoo, ajustar)
from tfm.detectores import crear
from tfm.rejillas import CLAVES, configuraciones

N_SERIES = {"NAB": 19, "A1": 67, "A3": 100, "A4": 100, "SMD": 28}
ESTOCASTICOS = {"isolation_forest", "extended_isolation_forest", "autoencoder"}
METODOS = list(CLAVES) + ["linea_base"]


def elegir(series, cuantas: int):
    """Las primeras series que tienen alguna anomalia en el tramo de prueba."""
    elegidas = []
    for s in series:
        if any(e["ini"] >= s.te[0] for e in s.eventos):
            elegidas.append(s)
        if len(elegidas) == cuantas:
            break
    return elegidas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conjuntos", default="NAB,A1,SMD")
    ap.add_argument("--series", type=int, default=2)
    ap.add_argument("--max-configs", type=int, default=3)
    a = ap.parse_args()

    cfg, datos, rutas = cargar_yaml("protocolo.yaml"), cargar_yaml("datos.yaml"), cargar_rutas()
    semilla_val = cfg["semillas"]["generacion_anomalias"] + 1_000_000
    filas = []
    for conj in a.conjuntos.split(","):
        gen = {"NAB": lambda: series_nab(rutas, cfg), "SMD": lambda: series_smd(rutas, cfg)}.get(
            conj, lambda: series_yahoo(rutas, cfg, datos, conj))()
        for s in elegir(gen, 1 if conj == "SMD" else a.series):
            xs = escalar(s)
            specs = especificaciones(s, xs, cfg, s.va, semilla_val, cfg["hiperparametros"]["copias_validacion_por_tipo_y_serie"])
            copias = preparar_copias(xs, specs, s.w_eval)
            print(f"\n[{conj}] {s.nombre}: n = {len(xs)}, entren {s.tr[1] - s.tr[0]}, valid {s.va[1] - s.va[0]}, "
                  f"prueba {s.te[1] - s.te[0]}, copias de validacion {len(copias)}")
            for metodo in METODOS:
                if metodo == "linea_base":
                    confs = [{}]
                else:
                    todas = configuraciones(metodo, {"NAB": "nab", "SMD": "smd"}.get(conj, "yahoo"), cfg)
                    idx = np.unique(np.linspace(0, len(todas) - 1, min(a.max_configs, len(todas))).astype(int))
                    confs = [todas[i] for i in idx]
                for c in confs:
                    t0 = time.perf_counter()
                    r = evaluar_configuracion(s, xs, metodo, c, copias, cfg, semilla=1)
                    # cronometro de la puntuacion de todo el tramo de prueba (no se calcula ninguna metrica)
                    det = crear(metodo, c, cfg, 1)
                    ajustar(det, xs, c.get("w", 1), s.tr)
                    t = time.perf_counter()
                    puntuar_rango(det, xs, c.get("w", 1), s.te[0], s.te[1])
                    t_test = time.perf_counter() - t
                    filas.append({"conjunto": conj, "serie": s.nombre, "metodo": metodo, "w": c.get("w", 1),
                                  "t_ajuste": r["t_ajuste"], "t_puntuar_val": r["t_puntuar_val"],
                                  "t_copias": r["t_copias"], "t_test": t_test,
                                  "ap_medio": float(np.nanmean(r["ap"])), "prevalencia": float(np.mean(r["prevalencia"])), "n_copias": len(r["ap"]),
                                  "t_total": time.perf_counter() - t0})
                print(f"  {metodo:<26} {len(confs)} config(s)  ap medio = "
                      f"{np.mean([f['ap_medio'] for f in filas if f['serie'] == s.nombre and f['metodo'] == metodo]):.3f}  "
                      f"ajuste = {np.mean([f['t_ajuste'] for f in filas if f['serie'] == s.nombre and f['metodo'] == metodo]):.1f} s")

    df = pd.DataFrame(filas)
    carpeta = RAIZ / "results" / "piloto"
    carpeta.mkdir(parents=True, exist_ok=True)
    df.to_csv(carpeta / "piloto.csv", index=False)

    resumen = df.groupby(["conjunto", "metodo"])[["t_ajuste", "t_puntuar_val", "t_copias", "t_test", "ap_medio", "prevalencia"]].mean()
    n = [N_SERIES[c] for c, _ in resumen.index]
    est = resumen.assign(n_series=n)
    est["h_seleccion"] = est.n_series * 12 * (est.t_ajuste + est.t_puntuar_val + est.t_copias) / 3600
    semillas = [5 if m in ESTOCASTICOS else 1 for _, m in resumen.index]
    est["h_prueba"] = est.n_series * np.array(semillas) * (est.t_ajuste + est.t_test + 4 * est.t_copias) / 3600
    print("\n== Resumen (medias por configuracion, en segundos) y estimacion en horas de todo el conjunto")
    print(est[["t_ajuste", "t_puntuar_val", "t_copias", "t_test", "ap_medio", "prevalencia", "h_seleccion", "h_prueba"]]
          .round(3).to_string())
    print("\n== Horas estimadas por conjunto (suma de metodos, un solo proceso)")
    print(est.groupby("conjunto")[["h_seleccion", "h_prueba"]].sum().round(2).to_string())
    print("\nResultados guardados en", carpeta / "piloto.csv")


if __name__ == "__main__":
    main()
