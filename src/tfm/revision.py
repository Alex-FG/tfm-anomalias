"""Revision manual ciega de la clasificacion de anomalias reales y calculo del kappa de Cohen."""
import math

import numpy as np

CATEGORIAS = ["pico_abrupto", "degradacion_gradual", "fallo_sostenido", "no_clasificable"]


def muestra_revision(n_total: int, fraccion: float, minimo: int, semilla: int) -> list:
    """Indices de una muestra aleatoria del `fraccion` de las anomalias, con un minimo."""
    n = min(n_total, max(minimo, math.ceil(fraccion * n_total)))
    return sorted(np.random.default_rng(semilla).choice(n_total, size=n, replace=False).tolist())


def hoja_de_contacto(items: list, ruta_png, columnas: int = 4, contexto: int = 60, despues: int = 30) -> None:
    """Una imagen con varios paneles. Cada item: dict con id, x (serie), a, b.

    No se imprime el tipo ni el nombre de la serie: la revision es ciega.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    filas = math.ceil(len(items) / columnas)
    fig, ejes = plt.subplots(filas, columnas, figsize=(4.2 * columnas, 2.6 * filas), squeeze=False)
    for ax in ejes.ravel():
        ax.axis("off")
    for ax, it in zip(ejes.ravel(), items):
        x, a, b = np.asarray(it["x"], dtype=float), it["a"], it["b"]
        lo, hi = max(0, a - contexto), min(len(x), b + 1 + despues)
        ax.axis("on")
        ax.plot(np.arange(lo, hi) - a, x[lo:hi], lw=0.9, color="#1f4e79")
        ax.axvspan(0 - 0.5, b - a + 0.5, color="#d9534f", alpha=0.25)
        ax.set_title(f"ID {it['id']}", fontsize=10, loc="left")
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(ruta_png, dpi=90)
    plt.close(fig)


def kappa_de_cohen(manual: list, automatica: list) -> dict:
    """Kappa, acuerdo observado y matriz de confusion entre dos clasificaciones."""
    from sklearn.metrics import cohen_kappa_score, confusion_matrix
    k = float(cohen_kappa_score(manual, automatica, labels=CATEGORIAS))
    acuerdo = float(np.mean([m == a for m, a in zip(manual, automatica)]))
    matriz = confusion_matrix(manual, automatica, labels=CATEGORIAS)
    return {"kappa": k, "acuerdo": acuerdo, "matriz": matriz, "n": len(manual)}


def escala_landis_koch(k: float) -> str:
    for limite, nombre in [(0.0, "pobre"), (0.20, "leve"), (0.40, "aceptable"), (0.60, "moderado"),
                           (0.80, "sustancial")]:
        if k <= limite:
            return nombre
    return "casi perfecto"


def reconstruir_muestra(cfg_clasificacion: dict, dir_clasificacion, dir_revision):
    """Reconstruye que segmento es cada ID de la revision manual (misma semilla que scripts/04).

    Devuelve un DataFrame con la fila del segmento, el tipo automatico de dir_clasificacion
    (columna `tipo`), el tipo manual y el tipo automatico original de la clave (`tipo_auto`).
    Comprueba que conjunto y serie coinciden con la clave.
    """
    from pathlib import Path

    import pandas as pd

    dir_clasificacion, dir_revision = Path(dir_clasificacion), Path(dir_revision)
    todo = pd.concat([pd.read_csv(dir_clasificacion / "smd.csv"), pd.read_csv(dir_clasificacion / "yahoo_A1.csv")],
                     ignore_index=True)
    c = cfg_clasificacion
    el = muestra_revision(len(todo), c["fraccion_revision_manual"], c["minimo_revision_manual"], c["semilla_muestra"])
    orden = np.random.default_rng(c["semilla_muestra"] + 1).permutation(len(el))
    m = todo.iloc[[el[i] for i in orden]].reset_index(drop=True)
    m["id"] = np.arange(1, len(m) + 1)
    m = m.merge(pd.read_csv(dir_revision / "hoja_revision.csv"), on="id")
    clave = pd.read_csv(dir_revision / "clave_automatica_NO_ABRIR_hasta_terminar.csv")
    m = m.merge(clave[["id", "tipo_auto", "serie", "conjunto"]], on="id", suffixes=("", "_clave"))
    if not ((m["serie"] == m["serie_clave"]).all() and (m["conjunto"] == m["conjunto_clave"]).all()):
        raise ValueError("la muestra reconstruida no coincide con la clave")
    return m.drop(columns=["serie_clave", "conjunto_clave"])
