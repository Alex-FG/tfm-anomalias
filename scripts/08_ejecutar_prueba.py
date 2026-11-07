"""Etapa 10: ejecucion en el tramo de prueba con las configuraciones elegidas.

Por serie: ajusta cada metodo con su configuracion (cinco semillas en los metodos con componente
aleatoria), fija el umbral con la validacion limpia, puntua la prueba y, en NAB y SMD, puntua las
anomalias sinteticas inyectadas (20 por tipo). Guarda puntuaciones y umbrales; las metricas se
calculan despues. Es reanudable. Exige la etiqueta protocolo-v1 y results/seleccion/elegidas.json.

Uso:
    python scripts/08_ejecutar_prueba.py --conjunto NAB
"""
from tfm.entorno import fijar_un_hilo

fijar_un_hilo()      # debe ir antes de importar numpy, scikit-learn o TensorFlow

import argparse
import json
import sys
import time
from pathlib import Path

import joblib

from tfm.config import RAIZ, cargar_rutas, cargar_yaml
from tfm.ejecucion import ejecutar_serie, protocolo_congelado
from tfm.experimento import series_de

METODOS = ["isolation_forest", "extended_isolation_forest", "knn", "lof", "ocsvm", "pca", "autoencoder", "linea_base"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conjunto", required=True)
    ap.add_argument("--limite", type=int, default=0, help="solo las primeras N series (depuracion)")
    ap.add_argument("--salida", default=None, help="carpeta de resultados brutos")
    ap.add_argument("--elegidas", default=str(RAIZ / "results" / "seleccion" / "elegidas.json"))
    ap.add_argument("--sin-congelar", action="store_true")
    a = ap.parse_args()
    if not a.sin_congelar and not protocolo_congelado():
        sys.exit("El protocolo no esta congelado: falta la etiqueta protocolo-v1 (ver scripts/congelar_protocolo.py)")

    cfg, datos, rutas = cargar_yaml("protocolo.yaml"), cargar_yaml("datos.yaml"), cargar_rutas()
    elegidas = json.loads(Path(a.elegidas).read_text(encoding="utf-8"))[a.conjunto]
    faltan = [m for m in METODOS if m != "linea_base" and m not in elegidas]
    if faltan:
        sys.exit(f"Faltan configuraciones elegidas para: {faltan}")
    base = Path(a.salida or rutas["resultados_brutos"]) / "prueba" / a.conjunto
    base.mkdir(parents=True, exist_ok=True)
    inyectar = a.conjunto in ("NAB", "SMD")
    for k, s in enumerate(series_de(a.conjunto, rutas, cfg, datos)):
        if a.limite and k >= a.limite:
            break
        destino = base / f"{s.id:03d}.joblib"
        if destino.exists():
            print(f"[{a.conjunto}] {s.id:03d} ya hecha", flush=True)
            continue
        t = time.perf_counter()
        r = ejecutar_serie(s, cfg, elegidas, METODOS, inyectar)
        joblib.dump(r, destino, compress=3)
        print(f"[{a.conjunto}] {s.id:03d} {s.nombre}: {len(r['specs'])} anomalias inyectadas, "
              f"{time.perf_counter() - t:.0f} s", flush=True)
    print(f"[{a.conjunto}] ejecucion terminada", flush=True)


if __name__ == "__main__":
    main()
