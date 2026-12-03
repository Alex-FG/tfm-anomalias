"""Revision 2, E2: seleccion de hiperparametros anidada en la validacion cruzada del marco.

La seleccion del protocolo (apartado 4.3) eligio una configuracion por conjunto con la validacion de todas sus
series, y la validacion cruzada del marco (apartado 4.7) usa esas configuraciones. Este script repite la eleccion en
cada particion solo con las series de construccion, con las mismas particiones del marco, y cuenta cuantas
elecciones cambian. Solo usa el tramo de validacion (AUC-PR de las copias con anomalias inyectadas).

Lee <resultados_brutos>/seleccion/<conjunto>/*.json y results/seleccion/elegidas.json.
Escribe results/revision2/seleccion_anidada/particiones.csv y resumen.csv.

Uso (menos de 5 minutos):
    python scripts/18_seleccion_anidada.py
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from tfm.config import RAIZ, cargar_rutas, cargar_yaml
from tfm.marco import particiones
from tfm.revision2 import ap_medio_config, ap_por_serie, elegir_con

CONJUNTOS = ["NAB", "A1", "A3", "A4", "SMD"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrada", default=None, help="carpeta de resultados brutos")
    ap.add_argument("--elegidas", default=str(RAIZ / "results" / "seleccion" / "elegidas.json"))
    ap.add_argument("--metricas", default=str(RAIZ / "results" / "metricas" / "metricas_serie.csv"))
    ap.add_argument("--salida", default=str(RAIZ / "results" / "revision2" / "seleccion_anidada"))
    ap.add_argument("--conjuntos", default=",".join(CONJUNTOS))
    a = ap.parse_args()
    rev = cargar_yaml("revision_2.yaml")["seleccion_anidada"]
    base = Path(a.entrada or cargar_rutas()["resultados_brutos"]) / "seleccion"
    elegidas = json.loads(Path(a.elegidas).read_text(encoding="utf-8"))
    ms = pd.read_csv(a.metricas, usecols=["conjunto", "serie"]) if Path(a.metricas).exists() else None
    sal = Path(a.salida)
    sal.mkdir(parents=True, exist_ok=True)
    filas, resumen = [], []
    for c in a.conjuntos.split(","):
        por = {}
        for f in sorted((base / c).glob("*.json")):
            r = json.loads(f.read_text(encoding="utf-8"))
            por[r["serie"]] = ap_por_serie(r)
        # las mismas series y particiones que la validacion del marco (DatosConjunto.series = series con metricas)
        series = sorted(ms[ms["conjunto"] == c]["serie"].unique()) if ms is not None else sorted(por)
        glob = elegir_con(por, sorted(por))
        for m, g in glob.items():
            if g["config"] != elegidas[c][m]["config"]:
                raise SystemExit(f"[{c}] {m}: la eleccion global no reproduce elegidas.json")
        for k, (cons, ev) in enumerate(particiones(series, rev["particiones"], rev["semilla"])):
            elec = elegir_con(por, cons)
            for m in sorted(glob):
                if m == "linea_base":
                    continue
                cg, cp = glob[m]["config"], elec[m]["config"]
                filas.append({"conjunto": c, "particion": k, "metodo": m, "config_global": cg, "config_particion": cp,
                              "params_global": json.dumps(glob[m]["params"]),
                              "params_particion": json.dumps(elec[m]["params"]), "igual": cg == cp,
                              "ap_eval_global": ap_medio_config(por, ev, m, cg),
                              "ap_eval_particion": ap_medio_config(por, ev, m, cp)})
        d = pd.DataFrame([f for f in filas if f["conjunto"] == c])
        resumen.append({"conjunto": c, "elecciones": len(d), "distintas": int((~d["igual"]).sum()),
                        "metodos_con_cambios": ";".join(sorted(d.loc[~d["igual"], "metodo"].unique())),
                        "dif_ap_eval_media": float((d["ap_eval_global"] - d["ap_eval_particion"]).mean())})
        print(f"[{c}] {resumen[-1]['distintas']} de {resumen[-1]['elecciones']} elecciones cambian", flush=True)
    pd.DataFrame(filas).to_csv(sal / "particiones.csv", index=False)
    pd.DataFrame(resumen).to_csv(sal / "resumen.csv", index=False)
    print(pd.DataFrame(resumen).round(4).to_string(index=False))
    print("\nGuardado en", sal)


if __name__ == "__main__":
    main()
