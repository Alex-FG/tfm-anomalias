"""Etapa 4b: kappa de Cohen entre tu clasificacion manual y la automatica.

Ejecutalo solo despues de rellenar hoja_revision.csv.

Uso:
    python scripts/05_kappa.py
"""
from pathlib import Path

import pandas as pd

from tfm.config import cargar_rutas
from tfm.revision import CATEGORIAS, escala_landis_koch, kappa_de_cohen


def main() -> None:
    carpeta = Path(cargar_rutas()["resultados_brutos"]) / "revision_manual"
    hoja = pd.read_csv(carpeta / "hoja_revision.csv")
    clave = pd.read_csv(carpeta / "clave_automatica_NO_ABRIR_hasta_terminar.csv")
    d = hoja.merge(clave, on="id")
    faltan = d["tipo_manual"].isna().sum()
    invalidos = d[~d["tipo_manual"].isna() & ~d["tipo_manual"].isin(CATEGORIAS)]
    if faltan or len(invalidos):
        print(f"Faltan {faltan} filas y hay {len(invalidos)} con categoria no valida: {invalidos['id'].tolist()}")
        return
    r = kappa_de_cohen(d["tipo_manual"].tolist(), d["tipo_auto"].tolist())
    print(f"n = {r['n']}   acuerdo observado = {r['acuerdo']:.3f}   kappa = {r['kappa']:.3f} ({escala_landis_koch(r['kappa'])})")
    print("Criterio del protocolo: kappa > 0,6 ->", "CUMPLE" if r["kappa"] > 0.6 else "NO CUMPLE (revisar umbrales una sola vez)")
    print("\nMatriz de confusion (filas: manual, columnas: automatica)")
    print(pd.DataFrame(r["matriz"], index=CATEGORIAS, columns=CATEGORIAS).to_string())
    print("\nPor conjunto:")
    for c, g in d.groupby("conjunto"):
        print(f"  {c}: n = {len(g)}, acuerdo = {(g['tipo_manual'] == g['tipo_auto']).mean():.3f}")


if __name__ == "__main__":
    main()
