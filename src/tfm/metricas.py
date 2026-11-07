"""Metricas de evaluacion por serie (apartado 4.5) a partir de las puntuaciones guardadas.

Todo se calcula sin volver a ejecutar ningun modelo. Convenciones:
  - Un instante esta en alerta si su puntuacion supera el umbral tau.
  - Los instantes en alerta separados por w_eval muestras o menos forman un evento de alerta.
  - Un evento real con inicio ini y fin fin se considera detectado si hay alguna alerta en su ventana
    [ini, fin + w_eval]. En NAB, ini es el inicio de la ventana etiquetada, que ya incluye la parte
    anterior al punto etiquetado (delta); en los demas conjuntos delta es nula.
  - t_det es el primer instante en alerta dentro de la ventana de deteccion.
  - La latencia es t_det - ref (ref es el punto etiquetado en NAB y el inicio en el resto); la
    anticipacion respecto a la linea base es t_det de la linea base menos t_det del metodo.
"""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

MIN_POR_MUESTRA = {"NAB": 5.0, "A1": 60.0, "A3": 60.0, "A4": 60.0, "SMD": 1.0}
NIVELES_IMPACTO = ("3", "4", "5")


def agrupar_alertas(indices, w_eval: int) -> list:
    """Une alertas separadas por w_eval muestras o menos en eventos (inicio, fin)."""
    if len(indices) == 0:
        return []
    eventos, ini, previo = [], int(indices[0]), int(indices[0])
    for i in indices[1:]:
        i = int(i)
        if i - previo > w_eval:
            eventos.append((ini, previo))
            ini = i
        previo = i
    eventos.append((ini, previo))
    return eventos


def evaluar_eventos(alerta, eventos: list, w_eval: int, m_d: int) -> dict:
    """Metricas por eventos de una serie. alerta: vector booleano; eventos: dicts ini, fin, ref."""
    alerta = np.asarray(alerta, dtype=bool)
    n = len(alerta)
    idx = np.flatnonzero(alerta)
    ev_alerta = agrupar_alertas(idx, w_eval)
    ventanas = [(e["ini"], min(e["fin"] + w_eval, n - 1)) for e in eventos]
    t_det = []
    for a, b in ventanas:
        dentro = idx[(idx >= a) & (idx <= b)]
        t_det.append(int(dentro[0]) if len(dentro) else None)
    detectados = sum(t is not None for t in t_det)
    solapan = [any(ae[0] <= b and ae[1] >= a for a, b in ventanas) for ae in ev_alerta]
    n_fa = len(solapan) - sum(solapan)
    en_ventana = np.zeros(n, dtype=bool)
    for a, b in ventanas:
        en_ventana[a:b + 1] = True
    precision = sum(solapan) / len(ev_alerta) if ev_alerta else np.nan
    recall = detectados / len(eventos) if eventos else np.nan
    pr = 0.0 if np.isnan(precision) else precision
    rc = 0.0 if np.isnan(recall) else recall
    f1 = 2 * pr * rc / (pr + rc) if (pr + rc) > 0 else (0.0 if eventos else np.nan)
    return {"n_eventos": len(eventos), "n_detectados": detectados, "precision_ev": precision,
            "recall_ev": recall, "f1_ev": f1, "n_alertas_evento": len(ev_alerta), "n_fa": n_fa,
            "fa_dia": n_fa / (n / m_d), "alertas_muestra": int((alerta & ~en_ventana).sum()) / n, "t_det": t_det}


def metricas_ranking(s, y, w_eval: int, con_vus: bool = True) -> dict:
    """AUC-ROC, AUC-PR (precision media) y VUS-PR de la puntuacion continua; NaN si no se pueden calcular."""
    s = np.asarray(s, dtype=float)
    y = np.asarray(y).astype(int)
    salida = {"auc_roc": np.nan, "auc_pr": np.nan, "vus_pr": np.nan}
    if y.sum() == 0 or y.sum() == len(y) or not np.isfinite(s).all():
        return salida
    salida["auc_roc"] = float(roc_auc_score(y, s))
    salida["auc_pr"] = float(average_precision_score(y, s))
    if con_vus:
        from vus.metrics import get_metrics
        salida["vus_pr"] = float(get_metrics(s, y, metric="vus", slidingWindow=int(w_eval))["VUS_PR"])
    return salida


def _t_det_copia(spec: dict, s, tau: float):
    """Primer instante absoluto en alerta dentro de la ventana de deteccion de una anomalia inyectada."""
    i = np.flatnonzero(np.asarray(s, dtype=float) > tau)
    return spec["t_ini"] + int(i[0]) if len(i) else None


def evaluar_resultado(r: dict, etiqueta_test, eventos_test: list, con_vus: bool = True) -> tuple:
    """Todas las metricas de una serie ejecutada (salida de ejecucion.ejecutar_serie).

    etiqueta_test y eventos_test estan en coordenadas del tramo de prueba. Devuelve tres listas de
    diccionarios: filas por serie y corrida, filas por evento real y filas por anomalia inyectada.
    """
    w, m_d = r["w_eval"], r["m_d"]
    filas_serie, filas_ev, filas_sint = [], [], []
    lb = next(v for v in r["metodos"].values() if v["metodo"] == "linea_base")
    t_lb_ev = evaluar_eventos(lb["s_test"] > lb["tau"], eventos_test, w, m_d)["t_det"]
    t_lb_sint = [_t_det_copia(sp, sc, lb["tau"]) for sp, sc in zip(r["specs"], lb["s_copias"])]
    for v in r["metodos"].values():
        s = v["s_test"].astype(float)
        base = {"conjunto": r["conjunto"], "serie": r["serie"], "id": r["id"], "metodo": v["metodo"],
                "semilla": v["semilla"]}
        es_lb = v["metodo"] == "linea_base"
        e1 = evaluar_eventos(s > v["tau"], eventos_test, w, m_d)
        e5 = evaluar_eventos(s > v["tau_5_por_dia"], eventos_test, w, m_d)
        fila = {**base, **metricas_ranking(s, etiqueta_test, w, con_vus), "tau": v["tau"],
                "tau_5": v["tau_5_por_dia"], "alertas_totales": int((s > v["tau"]).sum())}
        for k in ("n_eventos", "n_detectados", "precision_ev", "recall_ev", "f1_ev", "n_alertas_evento", "n_fa",
                  "fa_dia", "alertas_muestra"):
            fila[k] = e1[k]
        for k in ("precision_ev", "recall_ev", "f1_ev", "fa_dia", "alertas_muestra"):
            fila[k + "_5"] = e5[k]
        filas_serie.append(fila)
        for k, (e, t) in enumerate(zip(eventos_test, e1["t_det"])):
            t_lb = t_lb_ev[k]
            filas_ev.append({**base, "evento": k, "ini": e["ini"], "fin": e["fin"], "ref": e["ref"], "t_det": t,
                             "detectado": t is not None, "lat": t - e["ref"] if t is not None else np.nan,
                             "a_lb": t_lb - t if (t is not None and t_lb is not None and not es_lb) else np.nan})
        for k, (sp, sc) in enumerate(zip(r["specs"], v["s_copias"])):
            t, t5, t_lb = _t_det_copia(sp, sc, v["tau"]), _t_det_copia(sp, sc, v["tau_5_por_dia"]), t_lb_sint[k]
            f = {**base, "copia": k, "tipo": sp["tipo"], "subtipo": sp["subtipo"], "t_ini": sp["t_ini"],
                 "longitud": sp["longitud"], "detectada": t is not None, "detectada_5": t5 is not None,
                 "lat": t - sp["t_ini"] if t is not None else np.nan,
                 "a_lb": t_lb - t if (t is not None and t_lb is not None and not es_lb) else np.nan}
            if sp["tipo"] == "degradacion_gradual":
                for nivel in NIVELES_IMPACTO:
                    f[f"a_imp_{nivel}"] = sp["t_imp"][nivel] - t if t is not None else np.nan
            filas_sint.append(f)
    return filas_serie, filas_ev, filas_sint
