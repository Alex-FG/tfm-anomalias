"""Etapa 11: calcula las metricas de todas las series ejecutadas en prueba.

Lee las puntuaciones guardadas por scripts/08_ejecutar_prueba.py (no vuelve a ejecutar ningun
modelo) y escribe:
  results/metricas/metricas_serie.csv   una fila por serie, metodo y semilla
  results/metricas/eventos.csv          una fila por anomalia real, metodo y semilla (latencia, anticipacion)
  <resultados_brutos>/metricas/sinteticas.csv   una fila por anomalia inyectada, metodo y semilla

Uso:
    python scripts/09_calcular_metricas.py
    python scripts/09_calcular_metricas.py --conjuntos NAB --n-jobs 4 --sin-vus     (depuracion)
"""
from tfm.entorno import fijar_un_hilo

fijar_un_hilo()      # debe ir antes de importar numpy, scikit-learn o TensorFlow

import argparse
import time
from pathlib import Path

import joblib
import pandas as pd
from joblib import Parallel, delayed

from tfm.config import RAIZ, cargar_rutas, cargar_yaml
from tfm.experimento import series_de
from tfm.metricas import MIN_POR_MUESTRA, evaluar_resultado

CONJUNTOS = ["NAB", "A1", "A3", "A4", "SMD"]


def tarea(s) -> dict:
    """Solo lo necesario para evaluar: etiquetas y eventos del tramo de prueba, en coordenadas de la prueba."""
    a, b = s.te
    eventos = [{"ini": e["ini"] - a, "fin": e["fin"] - a, "ref": e["ref"] - a} for e in s.eventos if e["ini"] >= a]
    return {"id": s.id, "etiqueta_test": s.etiqueta[a:b], "eventos": eventos}


def trabajar(ruta: Path, t: dict, con_vus: bool):
    r = joblib.load(ruta)
    return evaluar_resultado(r, t["etiqueta_test"], t["eventos"], con_vus)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conjuntos", default=",".join(CONJUNTOS))
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--sin-vus", action="store_true", help="omite VUS-PR (depuracion)")
    ap.add_argument("--entrada", default=None, help="carpeta de resultados brutos")
    ap.add_argument("--salida", default=None, help="carpeta results/metricas")
    a = ap.parse_args()
    cfg, datos, rutas = cargar_yaml("protocolo.yaml"), cargar_yaml("datos.yaml"), cargar_rutas()
    base = Path(a.entrada or rutas["resultados_brutos"])
    salida = Path(a.salida or RAIZ / "results" / "metricas")
    salida.mkdir(parents=True, exist_ok=True)
    destino_sint = Path(a.salida) if a.salida else base / "metricas"
    destino_sint.mkdir(parents=True, exist_ok=True)

    todas_serie, todos_ev, todas_sint = [], [], []
    for c in a.conjuntos.split(","):
        t0 = time.perf_counter()
        tareas = []
        for s in series_de(c, rutas, cfg, datos):
            ruta = base / "prueba" / c / f"{s.id:03d}.joblib"
            if ruta.exists():
                tareas.append((ruta, tarea(s)))
        if not tareas:
            print(f"[{c}] sin resultados de prueba, se omite")
            continue
        res = Parallel(n_jobs=a.n_jobs)(delayed(trabajar)(r, t, not a.sin_vus) for r, t in tareas)
        for fs, fe, fy in res:
            todas_serie += fs
            todos_ev += fe
            todas_sint += fy
        print(f"[{c}] {len(tareas)} series, {time.perf_counter() - t0:.0f} s", flush=True)

    ms = pd.DataFrame(todas_serie)
    ms["min_por_muestra"] = ms["conjunto"].map(MIN_POR_MUESTRA)
    ms.to_csv(salida / "metricas_serie.csv", index=False)
    ev = pd.DataFrame(todos_ev)
    ev["min_por_muestra"] = ev["conjunto"].map(MIN_POR_MUESTRA)
    ev.to_csv(salida / "eventos.csv", index=False)
    sy = pd.DataFrame(todas_sint)
    sy.to_csv(destino_sint / "sinteticas.csv", index=False)
    print(f"\nmetricas_serie: {len(ms)} filas; eventos: {len(ev)}; sinteticas: {len(sy)}")
    print("Guardado en", salida, "y", destino_sint)


if __name__ == "__main__":
    main()
