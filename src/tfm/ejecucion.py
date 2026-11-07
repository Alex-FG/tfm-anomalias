"""Seleccion de hiperparametros (validacion) y ejecucion en prueba, serie a serie.

La seleccion solo usa el tramo de validacion. La ejecucion en prueba usa la configuracion
elegida por conjunto, congelada antes de tocar la prueba. Los resultados brutos (puntuaciones
y umbrales) se guardan para calcular despues las metricas sin volver a ejecutar los modelos.
"""
import subprocess
import time

import numpy as np

from .anomalias import dilatar
from .config import RAIZ
from .detectores import crear
from .experimento import (CLAVE_CONJUNTO, ajustar, escalar, especificaciones, evaluar_configuracion,
                          preparar_copias, puntuar_rango, puntuar_segmento, umbral)
from .rejillas import configuraciones


ESTOCASTICOS = {"isolation_forest", "extended_isolation_forest", "autoencoder"}   # 5 repeticiones con semillas fijas


def commit_actual():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                              cwd=RAIZ).stdout.strip()
    except Exception:
        return None


def protocolo_congelado(etiqueta: str = "protocolo-v1") -> bool:
    """True si existe la etiqueta de Git que marca la congelacion del protocolo."""
    try:
        r = subprocess.run(["git", "tag", "--list", etiqueta], capture_output=True, text=True, cwd=RAIZ)
        return etiqueta in r.stdout.split()
    except Exception:
        return False


# ---------------------------------------------------------------- seleccion
def seleccion_serie(serie, cfg: dict, metodos: list, semilla_modelo: int = 1) -> dict:
    """AUC-PR de cada configuracion de cada metodo en las copias de validacion de una serie."""
    xs = escalar(serie)
    clave = CLAVE_CONJUNTO[serie.conjunto]
    semilla_val = cfg["semillas"]["generacion_anomalias"] + 1_000_000
    n_copias = cfg["hiperparametros"]["copias_validacion_por_tipo_y_serie"]
    specs = especificaciones(serie, xs, cfg, serie.va, semilla_val, n_copias)
    copias = preparar_copias(xs, specs, serie.w_eval)
    filas = []
    for m in metodos:
        confs = [{}] if m == "linea_base" else configuraciones(m, clave, cfg)
        for i, c in enumerate(confs):
            r = evaluar_configuracion(serie, xs, m, c, copias, cfg, semilla_modelo)
            filas.append({"metodo": m, "config": i, "params": c, "ap": r["ap"], "prevalencia": r["prevalencia"],
                          "t_ajuste": r["t_ajuste"]})
    return {"serie": serie.nombre, "conjunto": serie.conjunto, "n_copias": len(copias),
            "tipos": [[s["tipo"], s["subtipo"]] for s in specs], "filas": filas}


def elegir_configuraciones(resultados: list) -> tuple:
    """Configuracion con mayor AUC-PR media por metodo: primero la media de cada serie, despues entre series.

    Devuelve (mejores, tabla): mejores[metodo] = {config, params, ap_medio, n_series}; tabla es una
    lista de filas con todas las configuraciones evaluadas. Los empates los gana la configuracion de menor indice.
    """
    por = {}
    for r in resultados:
        for f in r["filas"]:
            a = np.array(f["ap"], dtype=float)
            if a.size and np.isfinite(a).any():
                v = por.setdefault((f["metodo"], f["config"]), {"params": f["params"], "series": []})
                v["series"].append(float(np.nanmean(a)))
    mejores, tabla = {}, []
    for (m, i), v in sorted(por.items()):
        media = float(np.mean(v["series"]))
        tabla.append({"metodo": m, "config": i, "params": v["params"], "ap_medio": media, "n_series": len(v["series"])})
        if m not in mejores or media > mejores[m]["ap_medio"]:
            mejores[m] = {"config": i, "params": v["params"], "ap_medio": media, "n_series": len(v["series"])}
    return mejores, tabla


# ---------------------------------------------------------------- prueba
def ejecutar_serie(serie, cfg: dict, elegidas: dict, metodos: list, inyectar: bool) -> dict:
    """Ejecuta los metodos con su configuracion elegida y guarda puntuaciones y umbrales.

    inyectar: genera 20 anomalias por tipo en el tramo de prueba (solo NAB y SMD).
    """
    xs = escalar(serie)
    a_v, b_v = serie.va
    a_t, b_t = serie.te
    specs, copias = [], []
    if inyectar:
        specs = especificaciones(serie, xs, cfg, serie.te, cfg["semillas"]["generacion_anomalias"],
                                 cfg["anomalias_sinteticas"]["por_tipo_y_serie"])
        copias = preparar_copias(xs, specs, serie.w_eval)
    excluir = dilatar(serie.etiqueta[a_v:b_v], serie.w_eval)
    repeticiones = cfg["semillas"]["repeticiones"]
    salida = {"serie": serie.nombre, "conjunto": serie.conjunto, "id": serie.id, "tr": serie.tr, "va": serie.va,
              "te": serie.te, "w_eval": serie.w_eval, "m_d": serie.m_d, "specs": specs, "commit": commit_actual(),
              "metodos": {}}
    for m in metodos:
        params = {} if m == "linea_base" else elegidas[m]["params"]
        w = params.get("w", 1)
        for sem in (repeticiones if m in ESTOCASTICOS else repeticiones[:1]):
            det = crear(m, params, cfg, sem)
            t = time.perf_counter()
            ajustar(det, xs, w, serie.tr)
            t_ajuste = time.perf_counter() - t
            s_val = puntuar_rango(det, xs, w, a_v, b_v)
            salida["metodos"][f"{m}|{sem}"] = {
                "metodo": m, "semilla": sem, "params": params,
                "tau": umbral(s_val, excluir, serie.m_d),
                "tau_5_por_dia": umbral(s_val, excluir, serie.m_d / 5),
                "s_test": puntuar_rango(det, xs, w, a_t, b_t).astype(np.float32),
                "s_copias": [puntuar_segmento(det, c["x"], c["desde"], w, c["lo"], c["hi"]).astype(np.float32)
                             for c in copias],
                "t_ajuste": t_ajuste,
            }
    return salida
