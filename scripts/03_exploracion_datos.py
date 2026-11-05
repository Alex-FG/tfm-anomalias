"""Etapa 2b: analisis exploratorio descriptivo de NAB, SMD y Yahoo.

Solo produce estadisticas agregadas por serie (results/exploracion/*.csv) y un resumen
por pantalla. No imprime ni guarda filas de datos. La particion se usa unicamente para
describir; ningun parametro del protocolo se decide aqui.

Uso:
    python scripts/03_exploracion_datos.py
"""
import numpy as np
import pandas as pd

from tfm.config import RAIZ, cargar_rutas, cargar_yaml
from tfm.datos import SMD_MAQUINAS, cargar_nab, cargar_smd, cargar_yahoo, listar_nab
from tfm.utiles import segmentos

SALIDA = RAIZ / "results" / "exploracion"
FR_ENTREN, FR_VALID = 0.30, 0.20     # NAB y Yahoo: 30/20/50


def resumen_etiqueta(y: np.ndarray, n: int) -> dict:
    seg = segmentos(y)
    k1, k2 = int(n * FR_ENTREN), int(n * (FR_ENTREN + FR_VALID))
    return {
        "frac_anomala": float(y.mean()),
        "n_segmentos": len(seg),
        "long_media_segmento": float(np.mean([b - a + 1 for a, b in seg])) if seg else 0.0,
        "pct_etiquetado_entren": float(100 * y[:k1].mean()),
        "anomalias_en_valid": bool(y[k1:k2].any()),
        "anomalias_en_prueba": bool(y[k2:].any()),
        "muestras_entren": k1,
    }


def exploracion_nab(rutas: dict) -> pd.DataFrame:
    filas = []
    for nombre in listar_nab(rutas["nab"]):
        s = cargar_nab(rutas["nab"], nombre)
        v = s["df"]["value"].to_numpy(float)
        paso = s["df"]["timestamp"].diff().dt.total_seconds().median()
        y = s["en_ventana"]
        filas.append({"serie": nombre, "n": len(v), "paso_s": paso, "nulos": int(np.isnan(v).sum()),
                      "n_puntos_etiquetados": len(s["puntos"]), "n_ventanas": len(s["ventanas"]),
                      **resumen_etiqueta(y, len(v))})
    return pd.DataFrame(filas)


def exploracion_yahoo(rutas: dict, cfg: dict, conjunto: str) -> pd.DataFrame:
    filas = []
    for nombre, v, y in cargar_yahoo(rutas["yahoo"], conjunto, cfg):
        filas.append({"serie": nombre, "n": len(v), "nulos": int(np.isnan(v).sum()),
                      "valores_distintos": int(len(np.unique(v))), **resumen_etiqueta(y, len(v))})
    return pd.DataFrame(filas)


def exploracion_smd(rutas: dict) -> pd.DataFrame:
    filas = []
    for m in SMD_MAQUINAS:
        s = cargar_smd(rutas["smd"], m)
        tr, te, y = s["train"], s["test"], s["etiqueta"]
        seg = segmentos(y)
        mediana = np.median(tr, axis=0)
        mad = np.median(np.abs(tr - mediana), axis=0)
        # comprobacion de la base de los indices de la interpretacion (0 o 1)
        ini_etiqueta = {a for a, _ in seg}
        ini_interp = [a for a, _, _ in s["interpretacion"]]
        desfase = {d for d in (0, 1) if all((a - d) in ini_etiqueta for a in ini_interp)}
        filas.append({"serie": m, "n_entren": len(tr), "n_prueba": len(te), "dim": tr.shape[1],
                      "nulos": int(np.isnan(tr).sum() + np.isnan(te).sum()),
                      "metricas_constantes_entren": int((tr.std(axis=0) == 0).sum()),
                      "metricas_mad_cero_entren": int((mad == 0).sum()),
                      "frac_anomala_prueba": float(y.mean()), "n_segmentos": len(seg),
                      "long_media_segmento": float(np.mean([b - a + 1 for a, b in seg])) if seg else 0.0,
                      "n_interpretaciones": len(s["interpretacion"]),
                      "base_indices_interpretacion": sorted(desfase)})
    return pd.DataFrame(filas)


def mostrar(titulo: str, df: pd.DataFrame, columnas: list) -> None:
    print(f"\n== {titulo}: {len(df)} series")
    print(df[columnas].describe().loc[["min", "50%", "max"]].round(3).to_string())


def main() -> None:
    SALIDA.mkdir(parents=True, exist_ok=True)
    rutas, cfg = cargar_rutas(), cargar_yaml("datos.yaml")

    nab = exploracion_nab(rutas)
    nab.to_csv(SALIDA / "nab.csv", index=False)
    mostrar("NAB", nab, ["n", "paso_s", "nulos", "frac_anomala", "n_segmentos", "muestras_entren"])
    print("series NAB con muestras de entrenamiento < 256:", int((nab["muestras_entren"] < 256).sum()))
    print("series NAB sin anomalias en prueba:", int((~nab["anomalias_en_prueba"]).sum()))

    for conj in ("A1", "A3", "A4"):
        d = exploracion_yahoo(rutas, cfg, conj)
        d.to_csv(SALIDA / f"yahoo_{conj}.csv", index=False)
        mostrar(f"Yahoo {conj}", d, ["n", "nulos", "valores_distintos", "frac_anomala", "n_segmentos"])
        print(f"  sin anomalias en prueba: {int((~d['anomalias_en_prueba']).sum())}"
              f"   con entrenamiento < 256: {int((d['muestras_entren'] < 256).sum())}"
              f"   % etiquetado en entrenamiento (media): {d['pct_etiquetado_entren'].mean():.2f}")

    smd = exploracion_smd(rutas)
    smd.to_csv(SALIDA / "smd.csv", index=False)
    mostrar("SMD", smd, ["n_entren", "n_prueba", "nulos", "metricas_constantes_entren",
                         "metricas_mad_cero_entren", "frac_anomala_prueba", "n_segmentos"])
    print("base de los indices de la interpretacion (por servidor):",
          smd["base_indices_interpretacion"].astype(str).value_counts().to_dict())
    print("\nTablas por serie guardadas en", SALIDA)


if __name__ == "__main__":
    main()
