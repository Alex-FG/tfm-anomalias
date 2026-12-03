"""Revision 2, E5a: amplitudes y duraciones de las anomalias inyectadas frente a las anomalias reales.

Compara, solo con estadisticas agregadas, la duracion L y la desviacion maxima D (en desviaciones robustas del
contexto, apartado 4.4) de los segmentos reales de SMD y de Yahoo A1 con los parametros de la Tabla 9 y con los
valores realizados en las anomalias inyectadas. Como en SMD muchos contextos son casi constantes y D se dispara,
se anade una amplitud en escala global, D_global: la desviacion maxima respecto a la mediana del contexto en
desviaciones tipicas del entrenamiento (rango intercuartilico / 1,349), la misma escala para reales e inyectadas. Anade, para las degradaciones inyectadas, en que punto de la rampa
se produce la primera alerta de cada metodo (fraccion detectada antes de la meseta y desviacion en ese instante).
NAB no se compara porque su etiqueta es una ventana que no delimita la extension de la anomalia.

Lee results/clasificacion/*.csv y <resultados_brutos>/prueba/{NAB,SMD}/*.joblib (semilla 11).
Escribe results/revision2/sinteticas/reales_resumen.csv, inyectadas_resumen.csv y degradaciones_rampa.csv.

Uso (unos minutos):
    python scripts/22_sinteticas_frente_a_reales.py
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from tfm.config import RAIZ, cargar_rutas, cargar_yaml
from tfm.experimento import escalar, series_de
from tfm.metricas import MIN_POR_MUESTRA

IQR_A_SIGMA = 1.349          # en una normal, el rango intercuartilico es 1,349 desviaciones tipicas

Q = [0.10, 0.25, 0.50, 0.75, 0.90]


def resumir(valores, prefijo):
    v = np.asarray(valores, dtype=float)
    v = v[np.isfinite(v)]
    out = {f"{prefijo}_n": len(v)}
    for q in Q:
        out[f"{prefijo}_p{int(q * 100)}"] = float(np.quantile(v, q)) if len(v) else np.nan
    return out


def d_global(d: pd.DataFrame, c: str, contexto: int = 60) -> np.ndarray:
    """Desviacion maxima de cada segmento real respecto a la mediana de su contexto, en sigmas del entrenamiento."""
    cfg, datos, rutas = cargar_yaml("protocolo.yaml"), cargar_yaml("datos.yaml"), cargar_rutas()
    por_nombre = {s.nombre: s for s in series_de(c, rutas, cfg, datos)}
    out = []
    for _, f in d.iterrows():
        s = por_nombre[f["serie"]]
        xs = escalar(s)[:, int(f["metrica"]) - 1]
        a, b = s.te[0] + int(f["a_prueba"]), s.te[0] + int(f["b_prueba"])
        if a < contexto:
            out.append(np.nan)
            continue
        out.append(float(np.abs(xs[a:b + 1] - np.median(xs[a - contexto:a])).max() * IQR_A_SIGMA))
    return np.array(out)


def reales(ruta_clas: Path, con_global: bool = True) -> pd.DataFrame:
    filas = []
    for nombre, c in [("smd.csv", "SMD"), ("yahoo_A1.csv", "A1")]:
        d = pd.read_csv(ruta_clas / nombre)
        d["D_global"] = d_global(d, c) if con_global else np.nan
        mpm = MIN_POR_MUESTRA[c]
        for tipo, g in [("todos", d)] + list(d.groupby("tipo")):
            L, D = g["longitud"].to_numpy(dtype=float), g["D"].to_numpy(dtype=float)
            filas.append({"conjunto": c, "tipo": tipo, **resumir(L, "L"), **resumir(L * mpm, "L_min"), **resumir(D, "D"),
                          **resumir(g["D_global"], "D_global"),
                          "frac_D_menor_4": float(np.mean(D < 4)), "frac_D_4_a_8": float(np.mean((D >= 4) & (D <= 8))),
                          "frac_D_mayor_8": float(np.mean(D > 8)), "frac_L_hasta_3": float(np.mean(L <= 3)),
                          "frac_L_30_a_240": float(np.mean((L >= 30) & (L <= 240)))})
    return pd.DataFrame(filas)


def inyectadas_y_rampa(base: Path):
    iny, rampa = [], []
    for c in ["NAB", "SMD"]:
        mpm = MIN_POR_MUESTRA[c]
        for f in sorted((base / "prueba" / c).glob("*.joblib")):
            r = joblib.load(f)
            for k, sp in enumerate(r["specs"]):
                iny.append({"conjunto": c, "tipo": sp["tipo"], "subtipo": sp["subtipo"], "longitud": sp["longitud"],
                            "amplitud": sp["amplitud"],
                            "amplitud_global": sp["amplitud"] * max(sp["sigma_loc"]) * IQR_A_SIGMA})
            for v in r["metodos"].values():
                if v["semilla"] != 11:
                    continue
                for sp, sc in zip(r["specs"], v["s_copias"]):
                    if sp["tipo"] != "degradacion_gradual":
                        continue
                    i = np.flatnonzero(np.asarray(sc, dtype=float) > v["tau"])
                    t = int(i[0]) if len(i) else None
                    nivel = sp["amplitud"] * min(t + 1, sp["rampa"]) / sp["rampa"] if t is not None else np.nan
                    rampa.append({"conjunto": c, "metodo": v["metodo"], "detectada": t is not None,
                                  "en_rampa": t is not None and t < sp["rampa"], "nivel_sigma_deteccion": nivel,
                                  "minutos_desde_inicio": t * mpm if t is not None else np.nan})
    I = pd.DataFrame(iny)
    fi = []
    for (c, tp, st), g in I.groupby(["conjunto", "tipo", "subtipo"], dropna=False):
        fi.append({"conjunto": c, "tipo": tp, "subtipo": st, **resumir(g["longitud"], "L"),
                   **resumir(g["longitud"] * MIN_POR_MUESTRA[c], "L_min"), **resumir(g["amplitud"], "A"),
                   **resumir(g["amplitud_global"], "A_global")})
    R = pd.DataFrame(rampa)
    fr = []
    for (c, m), g in R.groupby(["conjunto", "metodo"]):
        d = g[g["detectada"]]
        fr.append({"conjunto": c, "metodo": m, "n": len(g), "tasa_deteccion": g["detectada"].mean(),
                   "frac_detectadas_en_rampa": d["en_rampa"].mean() if len(d) else np.nan,
                   "frac_todas_en_rampa": g["en_rampa"].mean(),
                   "nivel_sigma_mediana": float(d["nivel_sigma_deteccion"].median()) if len(d) else np.nan,
                   "minutos_mediana": float(d["minutos_desde_inicio"].median()) if len(d) else np.nan})
    return pd.DataFrame(fi), pd.DataFrame(fr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clasificacion", default=str(RAIZ / "results" / "clasificacion"))
    ap.add_argument("--brutos", default=None)
    ap.add_argument("--salida", default=str(RAIZ / "results" / "revision2" / "sinteticas"))
    a = ap.parse_args()
    sal = Path(a.salida)
    sal.mkdir(parents=True, exist_ok=True)
    re_ = reales(Path(a.clasificacion))
    re_.to_csv(sal / "reales_resumen.csv", index=False)
    iy, ra = inyectadas_y_rampa(Path(a.brutos or cargar_rutas()["resultados_brutos"]))
    iy.to_csv(sal / "inyectadas_resumen.csv", index=False)
    ra.to_csv(sal / "degradaciones_rampa.csv", index=False)
    pd.set_option("display.width", 220)
    print("Anomalias reales (L en muestras, D en desviaciones robustas):")
    print(re_[["conjunto", "tipo", "L_n", "L_p50", "L_p90", "D_p10", "D_p50", "D_p90", "D_global_p10", "D_global_p50",
               "D_global_p90", "frac_D_menor_4", "frac_D_4_a_8", "frac_D_mayor_8"]].round(2).to_string(index=False))
    print("\nAnomalias inyectadas:")
    print(iy.round(2).to_string(index=False))
    print("\nDegradaciones inyectadas: deteccion durante la rampa (semilla 11):")
    print(ra.round(3).to_string(index=False))
    print("Guardado en", sal)


if __name__ == "__main__":
    main()
