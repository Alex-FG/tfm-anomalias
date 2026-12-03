"""Revision 2, E9: cuantas detecciones de anomalias inyectadas coinciden con alertas que ya existian sin inyeccion.

Una anomalia inyectada se cuenta como detectada si hay alguna alerta en su ventana [t_ini, t_fin + w_eval]. Un metodo
que pasa mucho tiempo en alerta puede acertar por coincidencia. Este script compara cada deteccion con la misma
ventana de la serie original, sin inyeccion, y con el mismo umbral:
  tasa    fraccion de anomalias detectadas (la del protocolo);
  fondo   fraccion de ventanas con alguna alerta en la serie original;
  exceso  tasa - fondo, con intervalo al 95 % por remuestreo de series;
  limpias tasa de deteccion solo en las ventanas sin alerta de fondo.
En las degradaciones repite ademas la anticipacion al impacto (4 sigma_loc) en las copias sin alerta de fondo.
No ejecuta ningun modelo: lee <resultados_brutos>/prueba/{NAB,SMD}/*.joblib y comprueba que la tasa reproduce
results/resumen/sinteticas_deteccion.csv.

Escribe results/revision2/fondo/deteccion_fondo.csv, por_serie.csv, anticipacion_limpias.csv y comprobacion.csv.

Uso (segundos):
    python scripts/25_deteccion_de_fondo.py
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from tfm.config import RAIZ, cargar_rutas, cargar_yaml
from tfm.estadistica import remuestreo_series
from tfm.metricas import MIN_POR_MUESTRA
from tfm.revision2 import deteccion_y_fondo

CONJUNTOS = ["NAB", "SMD"]


def leer(base: Path, conjuntos) -> pd.DataFrame:
    filas = []
    for c in conjuntos:
        for f in sorted((base / "prueba" / c).glob("*.joblib")):
            r = joblib.load(f)
            for v in r["metodos"].values():
                alerta = np.asarray(v["s_test"], dtype=float) > v["tau"]
                for k, (sp, x) in enumerate(zip(r["specs"], deteccion_y_fondo(alerta, r["te"][0], r["specs"],
                                                                              v["s_copias"], v["tau"]))):
                    a_imp = np.nan
                    if sp["tipo"] == "degradacion_gradual" and x["t"] is not None:
                        a_imp = (sp["t_imp"]["4"] - sp["t_ini"] - x["t"]) * MIN_POR_MUESTRA[c]
                    filas.append({"conjunto": c, "serie": r["serie"], "metodo": v["metodo"], "semilla": v["semilla"],
                                  "copia": k, "tipo": x["tipo"], "detectada": x["detectada"], "fondo": x["fondo"],
                                  "ambas": x["detectada"] and x["fondo"], "a_imp_4_min": a_imp})
    return pd.DataFrame(filas)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--brutos", default=None)
    ap.add_argument("--resumen", default=str(RAIZ / "results" / "resumen" / "sinteticas_deteccion.csv"))
    ap.add_argument("--salida", default=str(RAIZ / "results" / "revision2" / "fondo"))
    ap.add_argument("--conjuntos", default=",".join(CONJUNTOS))
    a = ap.parse_args()
    rev = cargar_yaml("revision_2.yaml")["fondo"]
    sal = Path(a.salida)
    sal.mkdir(parents=True, exist_ok=True)
    df = leer(Path(a.brutos or cargar_rutas()["resultados_brutos"]), a.conjuntos.split(","))

    # una fila por copia y metodo: media entre semillas (cada copia aporta un unico valor)
    cp = df.groupby(["conjunto", "serie", "metodo", "copia", "tipo"], as_index=False).agg(
        detectada=("detectada", "mean"), fondo=("fondo", "mean"), ambas=("ambas", "mean"), a_imp=("a_imp_4_min", "mean"))
    cp["exceso"] = cp["detectada"] - cp["fondo"]
    ps = cp.groupby(["conjunto", "tipo", "metodo", "serie"], as_index=False)[["detectada", "fondo", "exceso", "ambas"]].mean()
    ps.rename(columns={"detectada": "tasa"}).drop(columns="ambas").to_csv(sal / "por_serie.csv", index=False)
    filas, anti = [], []
    for (c, t, m), g in ps.groupby(["conjunto", "tipo", "metodo"]):
        lo, hi = remuestreo_series(g["exceso"].to_numpy(), rev["replicas_remuestreo"], rev["semilla_remuestreo"])
        k = cp[(cp["conjunto"] == c) & (cp["tipo"] == t) & (cp["metodo"] == m)]
        limpias = k[k["fondo"] == 0]
        filas.append({"conjunto": c, "tipo": t, "metodo": m, "n_series": len(g), "n_anomalias": len(k),
                      "tasa": k["detectada"].mean(), "fondo": k["fondo"].mean(), "exceso": k["exceso"].mean(),
                      "exceso_inf": lo, "exceso_sup": hi,
                      "fraccion_detecciones_con_fondo": float(k["ambas"].sum() / k["detectada"].sum())
                      if k["detectada"].sum() else np.nan,
                      "n_limpias": len(limpias), "tasa_limpias": limpias["detectada"].mean() if len(limpias) else np.nan})
        if t == "degradacion_gradual":
            det, det_l = k[k["detectada"] > 0], limpias[limpias["detectada"] > 0]
            anti.append({"conjunto": c, "metodo": m, "n_detectadas": len(det), "a_imp_mediana": det["a_imp"].median(),
                         "antes_del_impacto": float((det["a_imp"] > 0).mean()) if len(det) else np.nan,
                         "n_detectadas_limpias": len(det_l), "a_imp_mediana_limpias": det_l["a_imp"].median(),
                         "antes_del_impacto_limpias": float((det_l["a_imp"] > 0).mean()) if len(det_l) else np.nan})
    D, A = pd.DataFrame(filas), pd.DataFrame(anti)
    D.to_csv(sal / "deteccion_fondo.csv", index=False)
    A.to_csv(sal / "anticipacion_limpias.csv", index=False)

    ruta = Path(a.resumen)
    if ruta.exists():
        o = pd.read_csv(ruta)
        o = o[o["subtipo"] == "todos"][["conjunto", "tipo", "metodo", "tasa"]]
        x = D.merge(o, on=["conjunto", "tipo", "metodo"], suffixes=("", "_resumen"))
        # la tasa del resumen se redondea al numero entero de anomalias detectadas: se admite esa diferencia
        comp = pd.DataFrame([{"filas_comparadas": len(x),
                              "max_diferencia_tasa": float((x["tasa"] - x["tasa_resumen"]).abs().max())}])
        comp.to_csv(sal / "comprobacion.csv", index=False)
        print("Comprobacion frente a results/resumen (debe ser menor que 0,002):")
        print(comp.to_string(index=False))
    pd.set_option("display.width", 220)
    print("\nDeteccion y alertas de fondo:")
    print(D.round(3).to_string(index=False))
    print("\nAnticipacion al impacto en degradaciones, todas y sin alerta de fondo (minutos):")
    print(A.round(3).to_string(index=False))
    print("Guardado en", sal)


if __name__ == "__main__":
    main()
