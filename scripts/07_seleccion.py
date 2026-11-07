"""Etapa 9: seleccion de hiperparametros de un conjunto, solo con el tramo de validacion.

Para cada serie evalua las 12 configuraciones de cada metodo en copias de validacion con una
anomalia inyectada y guarda el AUC-PR de cada copia. Es reanudable: las series ya terminadas
se omiten. No usa nunca el tramo de prueba.

Uso:
    python scripts/07_seleccion.py --conjunto NAB
    (conjuntos: NAB, A1, A3, A4, SMD; normalmente se lanzan todos con scripts/lanzar.py seleccion)
"""
from tfm.entorno import fijar_un_hilo

fijar_un_hilo()      # debe ir antes de importar numpy, scikit-learn o TensorFlow

import argparse
import json
import sys
import time
from pathlib import Path

from tfm.config import cargar_rutas, cargar_yaml
from tfm.ejecucion import protocolo_congelado, seleccion_serie
from tfm.experimento import series_de

METODOS = ["isolation_forest", "extended_isolation_forest", "knn", "lof", "ocsvm", "pca", "autoencoder", "linea_base"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conjunto", required=True)
    ap.add_argument("--metodos", default=",".join(METODOS))
    ap.add_argument("--limite", type=int, default=0, help="solo las primeras N series (depuracion)")
    ap.add_argument("--salida", default=None, help="carpeta de resultados brutos (por defecto, la de rutas.local.yaml)")
    ap.add_argument("--sin-congelar", action="store_true", help="omite la comprobacion de la etiqueta protocolo-v1")
    a = ap.parse_args()
    if not a.sin_congelar and not protocolo_congelado():
        sys.exit("El protocolo no esta congelado: falta la etiqueta protocolo-v1 (ver scripts/congelar_protocolo.py)")

    cfg, datos, rutas = cargar_yaml("protocolo.yaml"), cargar_yaml("datos.yaml"), cargar_rutas()
    base = Path(a.salida or rutas["resultados_brutos"]) / "seleccion" / a.conjunto
    base.mkdir(parents=True, exist_ok=True)
    metodos = a.metodos.split(",")
    for k, s in enumerate(series_de(a.conjunto, rutas, cfg, datos)):
        if a.limite and k >= a.limite:
            break
        destino = base / f"{s.id:03d}.json"
        if destino.exists():
            print(f"[{a.conjunto}] {s.id:03d} ya hecha", flush=True)
            continue
        t = time.perf_counter()
        r = seleccion_serie(s, cfg, metodos)
        r["tiempo_s"] = time.perf_counter() - t
        destino.write_text(json.dumps(r), encoding="utf-8")
        print(f"[{a.conjunto}] {s.id:03d} {s.nombre}: {r['n_copias']} copias, {r['tiempo_s']:.0f} s", flush=True)
    print(f"[{a.conjunto}] seleccion terminada", flush=True)


if __name__ == "__main__":
    main()
