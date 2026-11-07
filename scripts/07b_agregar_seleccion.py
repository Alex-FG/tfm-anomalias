"""Etapa 9b: elige la configuracion de cada metodo por conjunto (mayor AUC-PR media en validacion).

Lee los resultados de scripts/07_seleccion.py y escribe:
  results/seleccion/<conjunto>_configuraciones.csv   todas las configuraciones con su AUC-PR medio
  results/seleccion/elegidas.json                     la configuracion elegida por conjunto y metodo

Uso:
    python scripts/07b_agregar_seleccion.py
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from tfm.config import RAIZ, cargar_rutas
from tfm.ejecucion import elegir_configuraciones

N_SERIES = {"NAB": 19, "A1": 67, "A3": 100, "A4": 100, "SMD": 28}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None, help="carpeta de resultados brutos")
    ap.add_argument("--destino", default=None, help="carpeta results/seleccion")
    a = ap.parse_args()
    base = Path(a.base or cargar_rutas()["resultados_brutos"]) / "seleccion"
    destino = Path(a.destino or RAIZ / "results" / "seleccion")
    destino.mkdir(parents=True, exist_ok=True)
    elegidas = {}
    for c, esperado in N_SERIES.items():
        archivos = sorted((base / c).glob("*.json"))
        if not archivos:
            continue
        resultados = [json.loads(p.read_text(encoding="utf-8")) for p in archivos]
        aviso = "" if len(archivos) == esperado else f"   AVISO: se esperaban {esperado} series"
        mejores, tabla = elegir_configuraciones(resultados)
        df = pd.DataFrame(tabla)
        df["params"] = df["params"].apply(json.dumps)
        df.to_csv(destino / f"{c}_configuraciones.csv", index=False)
        elegidas[c] = mejores
        sin = sum(r["n_copias"] == 0 for r in resultados)
        print(f"\n== {c}: {len(archivos)} series ({sin} sin copias de validacion){aviso}")
        for m, v in mejores.items():
            print(f"  {m:<26} config {v['config']:>2}  {json.dumps(v['params'])}   AUC-PR medio = {v['ap_medio']:.3f}"
                  f"  (series: {v['n_series']})")
    (destino / "elegidas.json").write_text(json.dumps(elegidas, indent=1), encoding="utf-8")
    print("\nGuardado", destino / "elegidas.json")


if __name__ == "__main__":
    main()
