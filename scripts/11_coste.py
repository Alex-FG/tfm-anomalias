"""Etapa 12: medicion del coste computacional de cada metodo con su configuracion elegida.

IMPORTANTE: cierra VMware, Ollama y cualquier otra aplicacion, y no uses el equipo mientras corre.
Se ejecuta en un solo proceso y con un unico hilo de CPU. Por cada conjunto se miden unas pocas
series elegidas al azar con una semilla fija (el coste depende de la longitud y la dimension, no de
cada serie concreta). Cada medicion se repite 5 veces y se informa de la mediana.

Uso:
    python scripts/11_coste.py                       (5 series por conjunto)
    python scripts/11_coste.py --series 2 --repeticiones 3 --conjuntos NAB     (depuracion)
"""
from tfm.entorno import fijar_un_hilo

fijar_un_hilo()      # debe ir antes de importar numpy, scikit-learn o TensorFlow

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from tfm.config import RAIZ, cargar_rutas, cargar_yaml
from tfm.coste import medir_coste
from tfm.detectores import crear
from tfm.experimento import ajustar, escalar, series_de
from tfm.preprocesamiento import ventanas_causales

CONJUNTOS = ["NAB", "A1", "A3", "A4", "SMD"]
METODOS = ["isolation_forest", "extended_isolation_forest", "knn", "lof", "ocsvm", "pca", "autoencoder", "linea_base"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conjuntos", default=",".join(CONJUNTOS))
    ap.add_argument("--series", type=int, default=5)
    ap.add_argument("--repeticiones", type=int, default=5)
    ap.add_argument("--elegidas", default=str(RAIZ / "results" / "seleccion" / "elegidas.json"))
    ap.add_argument("--salida", default=str(RAIZ / "results" / "coste"))
    a = ap.parse_args()
    cfg, datos, rutas = cargar_yaml("protocolo.yaml"), cargar_yaml("datos.yaml"), cargar_rutas()
    elegidas = json.loads(Path(a.elegidas).read_text(encoding="utf-8"))
    n_total = {"NAB": 19, "A1": 67, "A3": 100, "A4": 100, "SMD": 28}
    filas = []
    for c in a.conjuntos.split(","):
        azar = np.random.default_rng(cfg["semillas"]["generacion_anomalias"] + 7)
        ids = set(azar.choice(n_total[c], size=min(a.series, n_total[c]), replace=False).tolist())
        for s in series_de(c, rutas, cfg, datos):
            if s.id not in ids:
                continue
            xs = escalar(s)
            for m in METODOS:
                params = {} if m == "linea_base" else elegidas[c][m]["params"]
                w = params.get("w", 1)
                a_t, b_t = s.te
                if m == "linea_base":
                    entradas = xs[a_t:b_t]
                else:
                    entradas, _ = ventanas_causales(xs[a_t:b_t], w, previo=xs[max(0, a_t - w + 1):a_t])
                entradas = entradas[:5000]                                  # un lote fijo y comparable de ventanas
                t0 = time.perf_counter()
                r = medir_coste(lambda: crear(m, params, cfg, 11), lambda d: ajustar(d, xs, w, s.tr),
                                lambda d: (d.puntuar(entradas), len(entradas))[1], a.repeticiones)
                n_ent = (s.tr[1] - s.tr[0]) if m == "linea_base" else (s.tr[1] - s.tr[0] - w + 1)
                filas.append({"conjunto": c, "serie": s.nombre, "metodo": m, "w": w, "n_ventanas_entren": n_ent,
                              "dim_entrada": entradas.shape[1] if entradas.ndim > 1 else 1,
                              "n_metricas": xs.shape[1], **r})
                print(f"[{c}] {s.nombre} {m}: entren {r['t_entrenamiento_s']:.2f} s, inferencia "
                      f"{r['t_inferencia_ms_por_1000']:.1f} ms por 1000 ventanas, {time.perf_counter() - t0:.0f} s", flush=True)
    df = pd.DataFrame(filas)
    sal = Path(a.salida)
    sal.mkdir(parents=True, exist_ok=True)
    df.to_csv(sal / "coste.csv", index=False)
    df["inf_ms_por_ventana_y_metrica"] = df["t_inferencia_ms_por_1000"] / 1000 / df["n_metricas"]
    df["entren_s_por_metrica"] = df["t_entrenamiento_s"] / df["n_metricas"]
    print("\nMedianas por conjunto y metodo")
    print(df.groupby(["conjunto", "metodo"])[["t_entrenamiento_s", "t_inferencia_ms_por_1000", "memoria_entrenamiento_mb",
                                              "tamano_modelo_mb"]].median().round(3).to_string())
    print("\nGuardado en", sal / "coste.csv")


if __name__ == "__main__":
    main()
