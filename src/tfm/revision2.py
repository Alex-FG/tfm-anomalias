"""Funciones de los analisis de la revision 2 (posteriores a la congelacion del protocolo-v1).

Ninguna cambia el protocolo: reutilizan sus funciones y solo anaden medidas o variantes declaradas en
configs/revision_2.yaml y en desviaciones.md.
  E2  seleccion de hiperparametros con un subconjunto de series (seleccion anidada por particion)
  E3  agrupamiento de alertas con distintas separaciones, duracion de las falsas alertas y notificaciones
  E4  AUC-PR de validacion con y sin margen posterior en las etiquetas; configuraciones de la comprobacion
  E5  anomalias inyectadas con amplitud o duracion modificadas (mismas posiciones, diseno pareado)
  E8  deriva entre validacion y prueba
  E9  alertas de fondo: alertas que ya existian en la ventana de cada anomalia inyectada
"""
import copy
import time

import numpy as np
from sklearn.metrics import average_precision_score

from .anomalias import dilatar, tiempo_de_impacto
from .detectores import crear
from .experimento import ajustar, puntuar_rango, puntuar_segmento, umbral
from .metricas import agrupar_alertas


# ---------------------------------------------------------------- E2
def ap_por_serie(resultado: dict) -> dict:
    """{(metodo, config): (params, AP medio de la serie)} a partir de un JSON de seleccion."""
    out = {}
    for f in resultado["filas"]:
        a = np.array(f["ap"], dtype=float)
        if a.size and np.isfinite(a).any():
            out[(f["metodo"], f["config"])] = (f["params"], float(np.nanmean(a)))
    return out


def elegir_con(por_serie: dict, series: list) -> dict:
    """Como ejecucion.elegir_configuraciones, pero solo con las series indicadas (empates: menor indice)."""
    acumulado = {}
    for s in series:
        for (m, i), (params, v) in por_serie.get(s, {}).items():
            acumulado.setdefault((m, i), {"params": params, "valores": []})["valores"].append(v)
    mejores = {}
    for (m, i), d in sorted(acumulado.items()):
        media = float(np.mean(d["valores"]))
        if m not in mejores or media > mejores[m]["ap_medio"]:
            mejores[m] = {"config": i, "params": d["params"], "ap_medio": media}
    return mejores


def ap_medio_config(por_serie: dict, series: list, metodo: str, config: int) -> float:
    v = [por_serie[s][(metodo, config)][1] for s in series if (metodo, config) in por_serie.get(s, {})]
    return float(np.mean(v)) if v else np.nan


# ---------------------------------------------------------------- E3
def separacion_muestras(factor: float, w_eval: int) -> int:
    """Separacion maxima para unir alertas; factor 0 une solo muestras contiguas."""
    return 1 if factor == 0 else max(1, int(round(factor * w_eval)))


def analizar_alertas(alerta, eventos: list, w_eval: int, m_d: int, factores, min_por_muestra: float,
                     reenvio_min: float) -> list:
    """Una fila por separacion: falsas alertas por dia, notificaciones y duracion de los eventos falsos.

    alerta: vector booleano del tramo de prueba. eventos: dicts ini, fin (coordenadas de la prueba). Las ventanas
    de deteccion son las del protocolo, [ini, fin + w_eval], para todas las separaciones: solo cambia el agrupamiento.
    La duracion de un evento falso es su extension, de la primera a la ultima muestra en alerta.
    """
    alerta = np.asarray(alerta, dtype=bool)
    n = len(alerta)
    idx = np.flatnonzero(alerta)
    ventanas = [(e["ini"], min(e["fin"] + w_eval, n - 1)) for e in eventos]
    en_ventana = np.zeros(n, dtype=bool)
    for a, b in ventanas:
        en_ventana[a:b + 1] = True
    dias = n / m_d
    fraccion = float((alerta & ~en_ventana).sum()) / n
    filas = []
    for f in factores:
        g = separacion_muestras(f, w_eval)
        ev = agrupar_alertas(idx, g)
        falsos = [e for e in ev if not any(e[0] <= b and e[1] >= a for a, b in ventanas)]
        dur = np.array([(b - a + 1) * min_por_muestra for a, b in falsos], dtype=float)
        notif = int(np.sum(1 + np.floor(dur / reenvio_min))) if len(dur) else 0
        filas.append({"factor": f, "separacion_muestras": g, "n_eventos": len(ev), "n_fa": len(falsos),
                      "fa_dia": len(falsos) / dias, "notificaciones_dia": notif / dias,
                      "duracion_media_min": float(dur.mean()) if len(dur) else np.nan,
                      "duracion_max_min": float(dur.max()) if len(dur) else np.nan,
                      "duraciones_min": dur.tolist(), "fraccion_falsa_alerta": fraccion,
                      "minutos_falsa_alerta_dia": fraccion * 1440.0})
    return filas


# ---------------------------------------------------------------- E4
def configuraciones_revision(params_elegidos: dict, rejilla_w: list, extension: dict) -> list:
    """Barrido de la ventana con el resto fijo y extension de un paso en cada hiperparametro, con la ventana elegida.

    Devuelve dicts con params y etiqueta de origen: 'ventana' o 'extension:<clave>'. Sin duplicados.
    """
    salida, vistos = [], set()

    def anadir(p, origen):
        k = tuple(sorted(p.items()))
        if k not in vistos:
            vistos.add(k)
            salida.append({"params": p, "origen": origen})

    for w in rejilla_w:
        anadir({**params_elegidos, "w": w}, "ventana")
    for clave, valores in (extension or {}).items():
        for v in valores:
            anadir({**params_elegidos, clave: v}, f"extension:{clave}")
    return salida


def evaluar_con_etiquetados(serie, xs, metodo: str, params: dict, copias: list, cfg: dict, semilla: int) -> dict:
    """AUC-PR (precision media) de una configuracion en las copias de validacion con dos etiquetados.

    con_margen: [t_ini, t_fin + w_eval], el del protocolo (experimento.evaluar_configuracion).
    sin_margen: [t_ini, t_fin], solo las muestras alteradas. La exclusion de anomalias reales es la misma.
    """
    w = params.get("w", 1)
    a, b = serie.va
    det = crear(metodo, params, cfg, semilla)
    t = time.perf_counter()
    ajustar(det, xs, w, serie.tr)
    t_ajuste = time.perf_counter() - t
    s_val = puntuar_rango(det, xs, w, a, b)
    excluir = dilatar(serie.etiqueta[a:b], serie.w_eval)
    ap_con, ap_sin = [], []
    for c in copias:
        sc = s_val.copy()
        sc[c["lo"] - a: c["hi"] - a + 1] = puntuar_segmento(det, c["x"], c["desde"], w, c["lo"], c["hi"])
        m = ~excluir & np.isfinite(sc)
        y_con = np.zeros(b - a, dtype=int)
        y_con[c["lo"] - a: c["hi"] - a + 1] = 1
        y_sin = np.zeros(b - a, dtype=int)
        y_sin[c["spec"]["t_ini"] - a: c["spec"]["t_fin"] - a + 1] = 1
        ap_con.append(float(average_precision_score(y_con[m], sc[m])) if y_con[m].any() else np.nan)
        ap_sin.append(float(average_precision_score(y_sin[m], sc[m])) if y_sin[m].any() else np.nan)
    return {"ap_con_margen": ap_con, "ap_sin_margen": ap_sin, "t_ajuste": t_ajuste}


# ---------------------------------------------------------------- E5
def modificar_spec(spec: dict, f_amplitud: float, f_duracion: float, niveles=(3, 4, 5)) -> dict:
    """Misma anomalia (posicion, metricas, signo y sigma_loc) con la amplitud o la duracion multiplicadas.

    Los picos conservan su duracion (1 a 3 muestras). La metrica congelada no tiene amplitud. En las degradaciones
    se escala la rampa y la meseta sigue siendo la mitad; el impacto solo se define en los niveles alcanzables.
    """
    s = copy.deepcopy(spec)
    if s["tipo"] != "fallo_sostenido" or s["subtipo"] == "cambio_nivel":
        s["amplitud"] = spec["amplitud"] * f_amplitud
    if s["tipo"] == "degradacion_gradual":
        lr = max(2, int(round(spec["rampa"] * f_duracion)))
        s["rampa"], s["longitud"] = lr, lr + lr // 2
        s["t_imp"] = {str(nv): (tiempo_de_impacto(s["amplitud"], lr, s["t_ini"], nv) if s["amplitud"] >= nv else None)
                      for nv in niveles}
    elif s["tipo"] == "fallo_sostenido":
        s["longitud"] = max(1, int(round(spec["longitud"] * f_duracion)))
    s["t_fin"] = s["t_ini"] + s["longitud"] - 1
    return s


def detectar_copias(det, xs, w: int, copias: list, tau: float) -> list:
    """Primer instante en alerta de cada copia (relativo a t_ini) o None."""
    salida = []
    for c in copias:
        sc = puntuar_segmento(det, c["x"], c["desde"], w, c["lo"], c["hi"])
        i = np.flatnonzero(np.asarray(sc, dtype=float) > tau)
        salida.append(int(i[0]) if len(i) else None)
    return salida


def umbral_validacion(det, serie, xs, w: int) -> float:
    a, b = serie.va
    s_val = puntuar_rango(det, xs, w, a, b)
    return umbral(s_val, dilatar(serie.etiqueta[a:b], serie.w_eval), serie.m_d)


# ---------------------------------------------------------------- E8
def deriva(xs, va, te, cuantiles=(0.005, 0.995)) -> dict:
    """Deriva entre validacion y prueba de una serie escalada (n, d).

    fuera: fraccion de instantes de la prueba con alguna metrica fuera del intervalo [q_lo, q_hi] de la validacion.
    desplazamiento: media entre metricas de |mediana(prueba) - mediana(validacion)|, en unidades del escalado.
    """
    x = np.asarray(xs, dtype=float).reshape(len(xs), -1)
    v, t = x[va[0]:va[1]], x[te[0]:te[1]]
    lo, hi = np.quantile(v, cuantiles[0], axis=0), np.quantile(v, cuantiles[1], axis=0)
    varia = (hi - lo) > 0
    if not varia.any():
        varia = np.ones(x.shape[1], dtype=bool)
    fuera = ((t[:, varia] < lo[varia]) | (t[:, varia] > hi[varia])).any(axis=1)
    desp = np.abs(np.median(t, axis=0) - np.median(v, axis=0))[varia]
    return {"fuera": float(fuera.mean()), "desplazamiento": float(desp.mean())}


# ---------------------------------------------------------------- E9
def deteccion_y_fondo(alerta_test, inicio_test: int, specs: list, s_copias: list, tau: float) -> list:
    """Deteccion de cada anomalia inyectada y alerta de fondo en la misma ventana de la serie sin inyeccion.

    alerta_test: vector booleano de la prueba original (sin inyeccion); inicio_test: posicion absoluta de su primer
    instante; s_copias: puntuaciones de cada copia en su ventana de deteccion [t_ini, t_fin + w_eval].
    """
    al = np.asarray(alerta_test, dtype=bool)
    salida = []
    for sp, sc in zip(specs, s_copias):
        sc = np.asarray(sc, dtype=float)
        lo = sp["t_ini"] - inicio_test
        if lo < 0 or lo + len(sc) > len(al):
            raise ValueError("La ventana de deteccion queda fuera del tramo de prueba")
        i = np.flatnonzero(sc > tau)
        salida.append({"tipo": sp["tipo"], "subtipo": sp["subtipo"], "detectada": bool(len(i)),
                       "t": int(i[0]) if len(i) else None, "fondo": bool(al[lo:lo + len(sc)].any())})
    return salida
