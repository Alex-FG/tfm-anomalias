"""Etapa 4b: kappa de Cohen entre tu clasificacion manual y la automatica.

Ejecutalo solo despues de rellenar hoja_revision.csv. Informa del kappa inicial (Tabla 8 original,
guardada en la clave) y del final (umbrales tras la revision unica, en results/clasificacion).

Uso:
    python scripts/05_kappa.py
"""
from pathlib import Path

import pandas as pd

from tfm.config import RAIZ, cargar_rutas, cargar_yaml
from tfm.revision import CATEGORIAS, escala_landis_koch, kappa_de_cohen, reconstruir_muestra


def informe(titulo: str, manual: list, auto: list, conjunto: list) -> None:
    r = kappa_de_cohen(manual, auto)
    print(f"\n== {titulo}")
    print(f"n = {r['n']}   acuerdo observado = {r['acuerdo']:.3f}   kappa = {r['kappa']:.3f} ({escala_landis_koch(r['kappa'])})")
    print("Criterio del protocolo: kappa > 0,6 ->", "CUMPLE" if r["kappa"] > 0.6 else "NO CUMPLE")
    print("Matriz de confusion (filas: manual, columnas: automatica)")
    print(pd.DataFrame(r["matriz"], index=CATEGORIAS, columns=CATEGORIAS).to_string())
    d = pd.DataFrame({"manual": manual, "auto": auto, "conjunto": conjunto})
    for c, g in d.groupby("conjunto"):
        print(f"  {c}: n = {len(g)}, acuerdo = {(g['manual'] == g['auto']).mean():.3f}")


def main() -> None:
    carpeta = Path(cargar_rutas()["resultados_brutos"]) / "revision_manual"
    cfg = cargar_yaml("protocolo.yaml")["clasificacion_real"]
    d = reconstruir_muestra(cfg, RAIZ / "results" / "clasificacion", carpeta)
    faltan = d["tipo_manual"].isna().sum()
    invalidos = d[~d["tipo_manual"].isna() & ~d["tipo_manual"].isin(CATEGORIAS)]
    if faltan or len(invalidos):
        print(f"Faltan {faltan} filas y hay {len(invalidos)} con categoria no valida: {invalidos['id'].tolist()}")
        return
    informe("Inicial: Tabla 8 original", d["tipo_manual"].tolist(), d["tipo_auto"].tolist(), d["conjunto"].tolist())
    informe("Final: umbrales tras la revision unica", d["tipo_manual"].tolist(), d["tipo"].tolist(), d["conjunto"].tolist())
    print("\nEl kappa final se calcula en la misma muestra con la que se ajustaron los umbrales: es optimista."
          " La estimacion cruzada esta en scripts/05b_revisar_umbrales.py.")


if __name__ == "__main__":
    main()
