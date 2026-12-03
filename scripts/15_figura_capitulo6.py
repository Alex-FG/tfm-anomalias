"""Figura del capitulo 6: frente de Pareto entre deteccion e inferencia en el perfil de deteccion general.

Lee results/resumen/resumen_metodos.csv, results/marco/limites.csv y la tabla de recomendaciones, y escribe
reports/figuras/fig_pareto.png. Solo usa estadisticas agregadas. Por defecto marca la recomendacion de la primera
version de la regla (results/marco/tabla.csv); la figura de la memoria usa la regla definitiva.

Uso:
    python scripts/15_figura_capitulo6.py
    python scripts/15_figura_capitulo6.py --tabla results/revision2/marco/tabla.csv --salida reports/figuras/fig_pareto_regla_definitiva.png
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from tfm.config import RAIZ
from tfm.marco import METODOS, dominados

ABREV = {"linea_base": "LB", "isolation_forest": "IF", "extended_isolation_forest": "EIF", "knn": "kNN",
         "lof": "LOF", "ocsvm": "OC-SVM", "pca": "PCA", "autoencoder": "AE"}
CONJ = {"NAB": "NAB", "A1": "Yahoo A1", "A3": "Yahoo A3", "A4": "Yahoo A4", "SMD": "SMD"}
TINTA, TINTA2, GRIS, AZUL, NARANJA = "#0b0b0b", "#52514e", "#c9c8c2", "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.edgecolor": GRIS, "text.color": TINTA,
                     "axes.labelcolor": TINTA2, "xtick.color": TINTA2, "ytick.color": TINTA2})


def repartir(puntos, separacion):
    """Desplaza en vertical las etiquetas de los puntos cercanos para que no se pisen."""
    orden = sorted(puntos, key=lambda z: z[1])
    y_prev, out = -1e9, {}
    for m, y in orden:
        y_l = max(y, y_prev + separacion)
        out[m] = y_l
        y_prev = y_l
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tabla", default=str(RAIZ / "results" / "marco" / "tabla.csv"))
    ap.add_argument("--salida", default=str(RAIZ / "reports" / "figuras" / "fig_pareto.png"))
    a = ap.parse_args()
    rm = pd.read_csv(RAIZ / "results" / "resumen" / "resumen_metodos.csv")
    li = pd.read_csv(RAIZ / "results" / "marco" / "limites.csv")
    tb = pd.read_csv(a.tabla)
    fig, ejes = plt.subplots(3, 2, figsize=(6.1, 6.2))
    ejes = ejes.ravel()
    for ax, (c, nombre) in zip(ejes, CONJ.items()):
        y = rm[rm.conjunto == c].set_index("metodo")["vus_pr_media"]
        x = li[(li.conjunto == c) & (li.factor == 1)].set_index("metodo")["inferencia_ms_ventana"]
        dom = dominados(y, x, METODOS)
        rec = tb[(tb.conjunto == c) & (tb.tipo == "general") & (tb.recursos == "sin_restriccion")].recomendado.iloc[0]
        frente = sorted([m for m in METODOS if m not in dom], key=lambda m: x[m])
        ax.step([x[m] for m in frente], [y[m] for m in frente], where="post", color=AZUL, lw=1.2, zorder=2)
        for m in METODOS:
            ax.scatter(x[m], y[m], s=30, color=AZUL if m not in dom else "#8a8983", edgecolor="white", linewidth=1, zorder=3)
        ax.scatter(x[rec], y[rec], s=90, facecolor="none", edgecolor=NARANJA, linewidth=1.3, zorder=4)
        ax.set_xscale("log")
        ax.set_title(nombre, fontsize=8, loc="left", color=TINTA)
        rango = y.max() - y.min()
        ax.set_ylim(y.min() - 0.15 * rango, y.max() + 0.35 * rango)
        ax.set_xlim(x.min() / 2.5, x.max() * 9)
        pos = repartir([(m, y[m] + (0.09 * rango if m == "linea_base" else 0)) for m in METODOS], 0.125 * rango)
        for m in METODOS:
            ax.annotate(ABREV[m], (x[m], y[m]), xytext=(x[m] * 2.1, pos[m]), fontsize=6.5, va="center", color=TINTA,
                        arrowprops=dict(arrowstyle="-", color=GRIS, lw=0.4, shrinkA=0, shrinkB=3))
        ax.grid(True, axis="y", color="#ecebe6", lw=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ",")))
        ax.set_ylabel("VUS-PR medio")
        ax.set_xlabel("Inferencia por ventana y métrica (ms, escala logarítmica)", fontsize=6.5)
    ejes[-1].axis("off")
    ejes[-1].legend(handles=[
        Line2D([], [], marker="o", color=AZUL, lw=1.2, markersize=5, label="Método en el frente de Pareto"),
        Line2D([], [], marker="o", color="#8a8983", lw=0, markersize=5, label="Método dominado"),
        Line2D([], [], marker="o", markerfacecolor="none", markeredgecolor=NARANJA, lw=0, markersize=9,
               label="Recomendado por la regla\n(detección general, sin restricción)")],
        loc="center left", frameon=False, fontsize=7)
    fig.tight_layout(h_pad=1.2, w_pad=1.2)
    sal = Path(a.salida)
    sal.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(sal, dpi=220)
    print("Guardado", sal)


if __name__ == "__main__":
    main()
