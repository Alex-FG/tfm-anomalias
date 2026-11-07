"""Etapa 4a: clasificacion automatica de las anomalias reales de SMD y Yahoo A1 (Tabla 8).

Solo se clasifican los segmentos del tramo de prueba. Produce:
  results/clasificacion/smd.csv y yahoo_A1.csv   resultados por segmento (en el repositorio)
  <resultados_brutos>/revision_manual/           hojas de contacto, hoja_revision.csv y la clave
                                                 automatica (fuera del repositorio)

La revision manual es ciega: rellena hoja_revision.csv SIN abrir el archivo de la clave.

Uso:
    python scripts/04_clasificar_reales.py
"""
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from tfm.clasificacion import clasificar_segmento, desviaciones
from tfm.config import RAIZ, cargar_rutas, cargar_yaml
from tfm.datos import SMD_MAQUINAS, cargar_smd, cargar_yahoo
from tfm.revision import hoja_de_contacto, muestra_revision
from tfm.utiles import segmentos

CFG = cargar_yaml("protocolo.yaml")
DATOS = cargar_yaml("datos.yaml")
POR_HOJA = 12


def clasificar_smd(rutas):
    filas, series = [], {}
    for m in SMD_MAQUINAS:
        s = cargar_smd(rutas["smd"], m)
        x = np.vstack([s["train"], s["test"]])           # el contexto de los primeros segmentos viene del entrenamiento
        n0 = len(s["train"])
        for a, b in segmentos(s["etiqueta"]):
            ga, gb = a + n0, b + n0
            dims = [d - 1 for (ini, _, ds) in s["interpretacion"] if ini == a for d in ds]   # dims en base 1
            candidatas = dims if dims else list(range(x.shape[1]))
            mejor, D = None, -1.0
            for j in candidatas:
                r = desviaciones(x[:, j], ga, gb, CFG["clasificacion_real"]["contexto_muestras"])
                if r is not None and np.abs(r[0]).max() > D:
                    mejor, D = j, float(np.abs(r[0]).max())
            if mejor is None:
                mejor = candidatas[0]
            res = clasificar_segmento(x[:, mejor], ga, gb, CFG)
            filas.append({"conjunto": "SMD", "serie": m, "metrica": mejor + 1, "a_prueba": a, "b_prueba": b,
                          "con_interpretacion": bool(dims), **{k: v for k, v in res.items() if k not in ("a", "b")}})
            series[len(filas) - 1] = (x[:, mejor], ga, gb)
    return filas, series


def clasificar_yahoo_a1(rutas):
    filas, series = [], {}
    for nombre, v, y in cargar_yahoo(rutas["yahoo"], "A1", DATOS):
        k2 = int(len(v) * 0.5)                           # prueba = 50 % final
        for a, b in segmentos(y):
            if a < k2:
                continue
            res = clasificar_segmento(v, a, b, CFG)
            filas.append({"conjunto": "A1", "serie": nombre, "metrica": 1, "a_prueba": a - k2, "b_prueba": b - k2,
                          "con_interpretacion": False, **{k: val for k, val in res.items() if k not in ("a", "b")}})
            series[len(filas) - 1] = (v, a, b)
    return filas, series


def main() -> None:
    rutas = cargar_rutas()
    salida = RAIZ / "results" / "clasificacion"
    salida.mkdir(parents=True, exist_ok=True)
    f_smd, s_smd = clasificar_smd(rutas)
    f_a1, s_a1 = clasificar_yahoo_a1(rutas)
    for nombre, filas in (("smd", f_smd), ("yahoo_A1", f_a1)):
        df = pd.DataFrame(filas)
        df.to_csv(salida / f"{nombre}.csv", index=False)
        print(f"\n== {nombre}: {len(df)} segmentos en prueba")
        if "subtipo" not in df:
            df["subtipo"] = None
        print(df.groupby(["tipo", df["subtipo"].fillna("-")]).size().to_string())
        if "motivo" in df:
            print("motivos de no clasificable:", df["motivo"].value_counts().to_dict())
    if f_smd:
        print("\nSMD: segmentos sin interpretacion (se usaron las 38 metricas):",
              int((~pd.DataFrame(f_smd)["con_interpretacion"]).sum()))

    # ---- muestra para la revision manual ciega
    todo = [(f, s) for f, s in zip(f_smd, s_smd.values())] + [(f, s) for f, s in zip(f_a1, s_a1.values())]
    c = CFG["clasificacion_real"]
    elegidos = muestra_revision(len(todo), c["fraccion_revision_manual"], c["minimo_revision_manual"],
                                c["semilla_muestra"])
    orden = np.random.default_rng(c["semilla_muestra"] + 1).permutation(len(elegidos))   # mezcla SMD y A1
    elegidos = [elegidos[i] for i in orden]
    carpeta = Path(rutas["resultados_brutos"]) / "revision_manual"
    carpeta.mkdir(parents=True, exist_ok=True)
    if (carpeta / "hoja_revision.csv").exists():
        # protege la revision manual ya hecha: no se regenera la muestra, las hojas ni la clave
        print("\nYa existe una revision manual en", carpeta, "- no se sobrescribe. Borra la carpeta para regenerarla.")
        return
    items = [{"id": k + 1, "x": todo[i][1][0], "a": todo[i][1][1], "b": todo[i][1][2]} for k, i in enumerate(elegidos)]
    for h in range(0, len(items), POR_HOJA):
        hoja_de_contacto(items[h:h + POR_HOJA], carpeta / f"hoja_{h // POR_HOJA + 1:02d}.png")
    with (carpeta / "hoja_revision.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "tipo_manual"])
        w.writerows([[it["id"], ""] for it in items])
    with (carpeta / "clave_automatica_NO_ABRIR_hasta_terminar.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "tipo_auto", "conjunto", "serie"])
        for k, i in enumerate(elegidos):
            fila = todo[i][0]
            w.writerow([k + 1, fila["tipo"], fila["conjunto"], fila["serie"]])
    print(f"\nRevision manual: {len(items)} segmentos de {len(todo)} en {len(items) // POR_HOJA + (len(items) % POR_HOJA > 0)} hojas")
    print("Carpeta:", carpeta)
    print("Categorias validas para tipo_manual: pico_abrupto, degradacion_gradual, fallo_sostenido, no_clasificable")


if __name__ == "__main__":
    main()
