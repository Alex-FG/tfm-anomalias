"""Clasificacion automatica de anomalias reales en tres tipos (apartado 4.4, Tabla 8).

Orden de comprobacion: metrica congelada, pico abrupto, fallo sostenido abrupto,
degradacion gradual. Un segmento que no cumple ninguno es "no_clasificable".
"""
import numpy as np
from scipy.stats import spearmanr

from .anomalias import escala_robusta


def desviaciones(x, a: int, b: int, contexto: int = 60):
    """d_t = (x_t - mediana_C) / escala_C para t en [a, b], con C las `contexto` muestras previas."""
    x = np.asarray(x, dtype=float)
    if a < contexto:
        return None
    c = x[a - contexto: a]
    esc = escala_robusta(c)[0]
    return (x[a: b + 1] - np.median(c)) / esc, esc


def clasificar_segmento(x, a: int, b: int, cfg: dict) -> dict:
    """Clasifica el segmento [a, b] de una serie univariante (en SMD, la metrica mas desviada)."""
    t = cfg["clasificacion_real"]
    x = np.asarray(x, dtype=float)
    r = desviaciones(x, a, b, t["contexto_muestras"])
    salida = {"a": a, "b": b, "longitud": b - a + 1}
    if r is None:
        return {**salida, "tipo": "no_clasificable", "motivo": "contexto_insuficiente"}
    d, esc = r
    L = len(d)
    D = float(np.abs(d).max())
    t50 = int(np.argmax(np.abs(d) >= 0.5 * D))          # primer instante con |d| >= 50 % del maximo
    rho = float(spearmanr(np.arange(L), d).statistic) if L > 2 and np.ptp(d) > 1e-9 else 0.0
    salida.update({"D": D, "t50": t50, "rho": rho})

    cg, pk, ab, dg = (t["fallo_sostenido"]["congelada"], t["pico_abrupto"],
                      t["fallo_sostenido"]["abrupto"], t["degradacion_gradual"])
    # metrica congelada
    if L >= t["fallo_sostenido"]["duracion_min"]:
        v = np.lib.stride_tricks.sliding_window_view(x[a: b + 1], cg["ventana_std"]).std(axis=1)
        if (v < cg["std_max_mad"] * esc).mean() >= cg["persistencia_min"]:
            return {**salida, "tipo": "fallo_sostenido", "subtipo": "congelada"}
    # pico abrupto
    if L <= pk["duracion_max"] and D >= pk["desviacion_min"]:
        despues = x[b + 1: b + 1 + pk["muestras_retorno"]]
        if len(despues) == pk["muestras_retorno"]:
            retorno = np.median(np.abs((despues - np.median(x[a - t["contexto_muestras"]: a])) / esc))
            if retorno < pk["retorno_mediana_max"]:
                return {**salida, "tipo": "pico_abrupto"}
    # fallo sostenido abrupto
    if L >= t["fallo_sostenido"]["duracion_min"] and t50 <= ab["t50_max_muestras"] \
            and (np.abs(d) >= ab["desviacion_min"]).mean() >= ab["persistencia_min"]:
        return {**salida, "tipo": "fallo_sostenido", "subtipo": "abrupto"}
    # degradacion gradual
    if L >= dg["duracion_min"] and t50 >= dg["t50_min_fraccion"] * L and abs(rho) >= dg["spearman_min"]:
        return {**salida, "tipo": "degradacion_gradual"}
    return {**salida, "tipo": "no_clasificable", "motivo": "ningun_criterio"}
