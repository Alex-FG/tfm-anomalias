"""Figuras del capitulo 5: diagramas de diferencia critica y deteccion por tipo de anomalia inyectada.

Lee results/resumen y escribe reports/figuras/fig_cd_vus.png y fig_deteccion_tipos.png. Solo usa
estadisticas agregadas. Paleta categorica: slots 1 a 3 de la paleta validada del skill dataviz
(azul, naranja y aqua), que validan entre si para series de barras.

Uso:
    python scripts/13_figuras_capitulo5.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tfm.config import RAIZ

ABREV = {"linea_base": "LB", "isolation_forest": "IF", "extended_isolation_forest": "EIF", "knn": "kNN",
         "lof": "LOF", "ocsvm": "OC-SVM", "pca": "PCA", "autoencoder": "AE"}
ORDEN = ["linea_base", "isolation_forest", "extended_isolation_forest", "knn", "lof", "ocsvm", "pca", "autoencoder"]
TINTA, TINTA2, GRIS, ACENTO = "#0b0b0b", "#52514e", "#c9c8c2", "#eb6834"
SERIES = {"pico_abrupto": ("Pico abrupto", "#2a78d6"), "degradacion_gradual": ("Degradación gradual", "#eb6834"),
          "fallo_sostenido": ("Fallo sostenido", "#1baf7a")}
NOMBRE_CONJUNTO = {"NAB": "NAB", "A1": "Yahoo A1", "A3": "Yahoo A3", "A4": "Yahoo A4", "SMD": "SMD"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.edgecolor": GRIS, "text.color": TINTA,
                     "axes.labelcolor": TINTA2, "xtick.color": TINTA2, "ytick.color": TINTA2})


def coma(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


def panel_cd(ax, rangos: dict, cd: float, titulo: str):
    k = len(rangos)
    ax.set_xlim(-1.4, k + 2.4)
    ax.set_ylim(-2.9, 2.3)
    ax.axis("off")
    ax.set_title(titulo, fontsize=8, loc="left", color=TINTA)
    ax.plot([1, k], [0, 0], color=TINTA2, lw=1.0)
    for t in range(1, k + 1):
        ax.plot([t, t], [0, 0.12], color=TINTA2, lw=0.8)
        ax.text(t, 0.2, str(t), ha="center", va="bottom", fontsize=6.5, color=TINTA2)
    items = sorted(rangos.items(), key=lambda z: z[1])
    mitad = (k + 1) // 2
    for lado, grupo in (("izq", items[:mitad]), ("der", items[mitad:][::-1])):
        for j, (m, r) in enumerate(grupo):
            y = -0.6 - 0.55 * j
            x_txt = 0.6 if lado == "izq" else k + 0.4
            color = ACENTO if m == "linea_base" else TINTA
            ax.plot([r, r, x_txt], [0, y, y], color=color, lw=0.8)
            ax.text(x_txt + (-0.12 if lado == "izq" else 0.12), y, f"{ABREV[m]} {coma(r)}",
                    ha="right" if lado == "izq" else "left", va="center", fontsize=6.5, color=color)
    barras, previos = 0, []
    for i in range(len(items)):
        j = max(jj for jj in range(i, len(items)) if items[jj][1] - items[i][1] < cd)
        if j > i and not any(i >= a and j <= b for a, b in previos):
            previos.append((i, j))
            y = 0.62 + 0.3 * barras
            ax.plot([items[i][1] - 0.04, items[j][1] + 0.04], [y, y], color=TINTA, lw=2.2, solid_capstyle="round")
            barras += 1
    ax.plot([1, 1 + cd], [2.0, 2.0], color=TINTA, lw=1.0)
    ax.plot([1, 1], [1.93, 2.07], color=TINTA, lw=1.0)
    ax.plot([1 + cd, 1 + cd], [1.93, 2.07], color=TINTA, lw=1.0)
    ax.text(1 + cd / 2, 2.12, f"DC = {coma(cd)}", ha="center", va="bottom", fontsize=6.5, color=TINTA2)


def figura_cd(sal):
    fr = pd.read_csv(RAIZ / "results" / "resumen" / "friedman.csv")
    rg = pd.read_csv(RAIZ / "results" / "resumen" / "rangos.csv")
    fig, ejes = plt.subplots(3, 2, figsize=(6.4, 6.4))
    for ax, c in zip(ejes.ravel(), ["NAB", "A1", "A3", "A4", "SMD"]):
        f = fr[(fr.conjunto == c) & (fr.metrica == "vus_pr")].iloc[0]
        r = rg[(rg.conjunto == c) & (rg.metrica == "vus_pr")].set_index("metodo")["rango_medio"].to_dict()
        panel_cd(ax, r, f["dif_critica_nemenyi"], f"{NOMBRE_CONJUNTO[c]} (N = {int(f['N'])})")
    nota = ejes.ravel()[5]
    nota.axis("off")
    nota.text(0, 0.95, "LB: línea base\nIF: Isolation Forest\nEIF: Extended Isolation Forest\nkNN: k vecinos\n"
              "LOF: Local Outlier Factor\nOC-SVM: One-Class SVM\nPCA: análisis de componentes\n"
              "AE: autoencoder\n\nRango medio en VUS-PR, 1 = mejor.\nLas barras unen métodos cuya diferencia\n"
              "de rangos es menor que la diferencia\ncrítica (DC) de Nemenyi, α = 0,05.", va="top", ha="left",
              fontsize=6.5, color=TINTA2, transform=nota.transAxes, linespacing=1.35)
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    fig.savefig(sal / "fig_cd_vus.png", dpi=220, facecolor="white")
    plt.close(fig)


def figura_deteccion(sal):
    d = pd.read_csv(RAIZ / "results" / "resumen" / "sinteticas_deteccion.csv")
    d = d[d.subtipo == "todos"]
    fig, ejes = plt.subplots(2, 1, figsize=(6.4, 5.4), sharey=True)
    ancho = 0.25
    for ax, c in zip(ejes, ["NAB", "SMD"]):
        for i, (tipo, (nombre, color)) in enumerate(SERIES.items()):
            h = d[(d.conjunto == c) & (d.tipo == tipo)].set_index("metodo").loc[ORDEN]
            x = np.arange(len(ORDEN)) + (i - 1) * (ancho + 0.03)
            err = np.vstack([h["tasa"] - h["wilson_inf"], h["wilson_sup"] - h["tasa"]])
            ax.bar(x, h["tasa"], width=ancho, color=color, label=nombre, zorder=3)
            ax.errorbar(x, h["tasa"], yerr=err, fmt="none", ecolor=TINTA2, elinewidth=0.7, capsize=1.5, zorder=4)
        ax.set_xticks(np.arange(len(ORDEN)))
        ax.set_xticklabels([ABREV[m] for m in ORDEN])
        ax.set_ylim(0, 1)
        ax.set_ylabel("Tasa de detección")
        ax.set_title(f"{NOMBRE_CONJUNTO[c]}: una falsa alerta por día", fontsize=8, loc="left")
        ax.yaxis.grid(True, color="#e8e7e2", lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    ejes[0].legend(frameon=False, ncol=3, loc="upper right", fontsize=6.5)
    fig.tight_layout(h_pad=1.0)
    fig.savefig(sal / "fig_deteccion_tipos.png", dpi=220, facecolor="white")
    plt.close(fig)


def main() -> None:
    sal = RAIZ / "reports" / "figuras"
    sal.mkdir(parents=True, exist_ok=True)
    figura_cd(sal)
    figura_deteccion(sal)
    print("Figuras guardadas en", sal)


if __name__ == "__main__":
    main()
