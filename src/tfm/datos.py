"""Cargadores de NAB, SMD y Yahoo S5.

Solo se leen las columnas necesarias. En Yahoo A3 y A4 las columnas trend, noise y
seasonality* describen como se genero la serie y no se leen nunca (fuga de informacion).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .utiles import clave_natural

NAB_EXTRA = [
    "realKnownCause/cpu_utilization_asg_misconfiguration.csv",
    "realKnownCause/ec2_request_latency_system_failure.csv",
]
SMD_MAQUINAS = (
    [f"machine-1-{i}" for i in range(1, 9)]
    + [f"machine-2-{i}" for i in range(1, 10)]
    + [f"machine-3-{i}" for i in range(1, 12)]
)


# ---------------------------------------------------------------- NAB
def listar_nab(ruta_nab) -> list:
    """Las 19 series de NAB del protocolo: 17 de CloudWatch y 2 de causa conocida."""
    ruta_nab = Path(ruta_nab)
    aws = sorted(p.relative_to(ruta_nab / "data").as_posix()
                 for p in (ruta_nab / "data" / "realAWSCloudwatch").glob("*.csv"))
    return aws + NAB_EXTRA


def cargar_nab(ruta_nab, nombre: str) -> dict:
    """Serie de NAB con sus etiquetas puntuales y ventanas de anomalia.

    Devuelve: df (timestamp, value), puntos (lista de Timestamp), ventanas
    (lista de (inicio, fin)) y en_ventana (vector 0/1 alineado con df).
    """
    ruta_nab = Path(ruta_nab)
    df = pd.read_csv(ruta_nab / "data" / nombre, parse_dates=["timestamp"])
    etiquetas = json.loads((ruta_nab / "labels" / "combined_labels.json").read_text(encoding="utf-8"))
    ventanas = json.loads((ruta_nab / "labels" / "combined_windows.json").read_text(encoding="utf-8"))
    puntos = [pd.Timestamp(t) for t in etiquetas.get(nombre, [])]
    vent = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in ventanas.get(nombre, [])]
    en_ventana = np.zeros(len(df), dtype=int)
    for a, b in vent:
        en_ventana |= ((df["timestamp"] >= a) & (df["timestamp"] <= b)).to_numpy().astype(int)
    return {"df": df, "puntos": puntos, "ventanas": vent, "en_ventana": en_ventana}


# ---------------------------------------------------------------- SMD
def cargar_smd(ruta_smd, maquina: str) -> dict:
    """Servidor de SMD: entrenamiento y prueba (n x 38), etiqueta de prueba e interpretacion.

    La interpretacion es una lista de (inicio, fin, dimensiones) tal como figura en el
    archivo; la base 0 o 1 de los indices se comprueba en la etapa de exploracion.
    """
    ruta_smd = Path(ruta_smd)
    base = ruta_smd / "ServerMachineDataset"
    entren = np.loadtxt(base / "train" / f"{maquina}.txt", delimiter=",")
    prueba = np.loadtxt(base / "test" / f"{maquina}.txt", delimiter=",")
    etiqueta = np.loadtxt(base / "test_label" / f"{maquina}.txt").astype(int)
    interp = []
    for linea in (base / "interpretation_label" / f"{maquina}.txt").read_text().splitlines():
        if not linea.strip():
            continue
        rango, dims = linea.split(":")
        a, b = rango.split("-")
        interp.append((int(a), int(b), [int(x) for x in dims.split(",")]))
    return {"train": entren, "test": prueba, "etiqueta": etiqueta, "interpretacion": interp}


# ---------------------------------------------------------------- Yahoo
def cargar_yahoo(ruta_yahoo, conjunto: str, cfg_datos: dict):
    """Genera (nombre, valores, etiqueta) para A1, A3 o A4 en orden natural.

    La etiqueta es la union de las columnas indicadas en configs/datos.yaml
    (en A4, anomaly y changepoint). Se ignoran los archivos agregados *_all.csv.
    """
    cols = cfg_datos["yahoo"]["columnas"][conjunto]
    carpeta = Path(ruta_yahoo) / f"{conjunto}Benchmark"
    archivos = [f for f in carpeta.glob("*.csv") if not f.name.endswith("_all.csv")]
    for f in sorted(archivos, key=lambda p: clave_natural(p.name)):
        df = pd.read_csv(f, usecols=[cols["valor"]] + list(cols["etiqueta"]))
        etiqueta = df[list(cols["etiqueta"])].max(axis=1).astype(int).to_numpy()
        yield f.stem, df[cols["valor"]].to_numpy(dtype=float), etiqueta
