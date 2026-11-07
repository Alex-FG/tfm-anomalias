"""Orquestacion del experimento por serie: carga, particion, puntuacion, umbral y seleccion.

Convenciones:
  - Cada serie se representa con la serie completa x (n, d) y rangos (inicio, fin) de
    entrenamiento, validacion y prueba. En SMD, x es su entrenamiento original seguido de su prueba.
  - Las puntuaciones son por instante: la de t es la de la ventana que termina en t.
  - La seleccion de hiperparametros usa solo el tramo de validacion y anomalias inyectadas.
"""
import time

import numpy as np
from sklearn.metrics import average_precision_score

from .anomalias import TIPOS, aplicar, dilatar, generar_especificaciones
from .datos import SMD_MAQUINAS, cargar_nab, cargar_smd, cargar_yahoo, listar_nab
from .detectores import crear
from .preprocesamiento import EscaladorRobusto, ventanas_causales
from .utiles import segmentos

CLAVE_CONJUNTO = {"NAB": "nab", "A1": "yahoo", "A3": "yahoo", "A4": "yahoo", "SMD": "smd"}


class Serie:
    def __init__(self, id, conjunto, nombre, x, etiqueta, tr, va, te, w_eval, m_d, eventos):
        self.id, self.conjunto, self.nombre = id, conjunto, nombre
        self.x, self.etiqueta = x, etiqueta                  # etiqueta: vector 0/1 de instantes anomalos
        self.tr, self.va, self.te = tr, va, te               # rangos (inicio, fin)
        self.w_eval, self.m_d = w_eval, m_d
        self.eventos = eventos                               # lista de dict(ini, fin, ref) en indices de x


def _particion(n, fracciones):
    k1 = int(n * fracciones[0])
    k2 = int(n * (fracciones[0] + fracciones[1]))
    return (0, k1), (k1, k2), (k2, n)


def _eventos(etiqueta, referencia=None):
    return [{"ini": a, "fin": b, "ref": (referencia or {}).get(a, a)} for a, b in segmentos(etiqueta)]


# ---------------------------------------------------------------- cargadores
def series_nab(rutas, cfg):
    p = cfg["particiones"]["nab"]
    for i, nombre in enumerate(listar_nab(rutas["nab"])):
        s = cargar_nab(rutas["nab"], nombre)
        ts = s["df"]["timestamp"].to_numpy()
        x = s["df"]["value"].to_numpy(dtype=float).reshape(-1, 1)
        et = s["en_ventana"]
        puntos = [int(np.searchsorted(ts, np.datetime64(t))) for t in s["puntos"]]
        ref = {}
        for a, b in segmentos(et):
            dentro = [q for q in puntos if a <= q <= b]
            ref[a] = dentro[0] if dentro else a            # instante etiquetado: referencia de la latencia
        tr, va, te = _particion(len(x), p)
        yield Serie(i, "NAB", nombre, x, et, tr, va, te, cfg["w_eval"]["nab"], cfg["muestras_por_dia"]["nab"],
                    _eventos(et, ref))


def series_yahoo(rutas, cfg, datos, conjunto):
    p = cfg["particiones"]["yahoo"]
    for i, (nombre, v, y) in enumerate(cargar_yahoo(rutas["yahoo"], conjunto, datos)):
        tr, va, te = _particion(len(v), p)
        yield Serie(i, conjunto, nombre, v.reshape(-1, 1), y, tr, va, te, cfg["w_eval"]["yahoo"],
                    cfg["muestras_por_dia"]["yahoo"], _eventos(y))


def series_smd(rutas, cfg):
    frac = cfg["particiones"]["smd"]["entrenamiento_original"][0]
    for i, m in enumerate(SMD_MAQUINAS):
        s = cargar_smd(rutas["smd"], m)
        n_tr = len(s["train"])
        x = np.vstack([s["train"], s["test"]])
        et = np.concatenate([np.zeros(n_tr, dtype=int), s["etiqueta"]])
        k = int(n_tr * frac)
        yield Serie(i, "SMD", m, x, et, (0, k), (k, n_tr), (n_tr, len(x)), cfg["w_eval"]["smd"],
                    cfg["muestras_por_dia"]["smd"], _eventos(et))


# ---------------------------------------------------------------- preprocesamiento y puntuacion
def escalar(serie: Serie) -> np.ndarray:
    """Serie completa escalada con mediana e IQR del entrenamiento (nada de validacion ni prueba)."""
    return EscaladorRobusto().fit(serie.x[serie.tr[0]:serie.tr[1]]).transform(serie.x)


def ajustar(det, xs, w: int, tr) -> None:
    if det.usa_ventanas:
        W, _ = ventanas_causales(xs[tr[0]:tr[1]], w)
        det.ajustar(W)
    else:
        det.ajustar(xs[tr[0]:tr[1]])


def puntuar_rango(det, xs, w: int, a: int, b: int) -> np.ndarray:
    """Puntuaciones de los instantes a..b-1; el contexto de las primeras ventanas es el pasado."""
    if not det.usa_ventanas:
        return det.puntuar(xs[a:b])
    W, idx = ventanas_causales(xs[a:b], w, previo=xs[max(0, a - w + 1):a])
    s = np.full(b - a, np.nan)
    s[idx] = det.puntuar(W)
    return s


def puntuar_segmento(det, x_copia, desde: int, w: int, lo: int, hi: int) -> np.ndarray:
    """Puntuaciones de los instantes lo..hi de una copia cuyo array empieza en el instante `desde`."""
    if not det.usa_ventanas:
        return det.puntuar(x_copia[lo - desde: hi - desde + 1])
    W, idx = ventanas_causales(x_copia, w)
    absoluto = idx + desde
    ok = (absoluto >= lo) & (absoluto <= hi)
    s = np.full(hi - lo + 1, np.nan)
    if ok.any():
        s[absoluto[ok] - lo] = det.puntuar(W[ok])
    return s


def umbral(scores_val, excluir, m_d: int) -> float:
    """Cuantil 1 - 1/m_d de la puntuacion en la validacion limpia (presupuesto de 1 falsa alerta por dia)."""
    s = scores_val[~excluir & np.isfinite(scores_val)]
    return float(np.quantile(s, 1.0 - 1.0 / m_d))


# ---------------------------------------------------------------- anomalias sinteticas
def especificaciones(serie: Serie, xs, cfg, region, semilla, n_copias=None) -> list:
    specs = []
    for tipo in TIPOS:
        specs += generar_especificaciones(xs, serie.etiqueta, region, tipo, cfg, serie.w_eval, semilla,
                                          serie.id, n_copias)
    return specs


def preparar_copias(xs, specs, w_eval: int) -> list:
    """Para cada anomalia, solo el trozo de serie necesario para recalcular las ventanas afectadas."""
    n = len(xs)
    copias = []
    for s in specs:
        lo = s["t_ini"]
        hi = min(s["t_fin"] + w_eval, n - 1)         # ventana de deteccion [t_ini, t_fin + w_eval]
        desde = lo - w_eval
        rel = {**s, "t_ini": s["t_ini"] - desde, "t_fin": s["t_fin"] - desde}
        copias.append({"spec": s, "lo": lo, "hi": hi, "desde": desde, "x": aplicar(xs[desde:hi + 1], rel)})
    return copias


# ---------------------------------------------------------------- evaluacion en validacion
def evaluar_configuracion(serie: Serie, xs, metodo: str, params: dict, copias: list, cfg: dict, semilla: int = 0) -> dict:
    """Ajusta un detector, fija su umbral y mide AUC-PR (precision media) en las copias de validacion.

    Las etiquetas de cada copia son la ventana de deteccion de la anomalia inyectada
    [t_ini, t_fin + w_eval], igual para todos los metodos. Se excluyen del calculo las
    muestras cercanas (w_eval) a anomalias reales etiquetadas.
    """
    w = params.get("w", 1)
    a, b = serie.va
    det = crear(metodo, params, cfg, semilla)
    t = time.perf_counter()
    ajustar(det, xs, w, serie.tr)
    t_ajuste = time.perf_counter() - t
    t = time.perf_counter()
    s_val = puntuar_rango(det, xs, w, a, b)
    t_val = time.perf_counter() - t
    excluir = dilatar(serie.etiqueta[a:b], serie.w_eval)
    tau = umbral(s_val, excluir, serie.m_d)
    t = time.perf_counter()
    aps, prevs = [], []
    for c in copias:
        sc = s_val.copy()
        sc[c["lo"] - a: c["hi"] - a + 1] = puntuar_segmento(det, c["x"], c["desde"], w, c["lo"], c["hi"])
        y = np.zeros(b - a, dtype=int)
        y[c["lo"] - a: c["hi"] - a + 1] = 1
        m = ~excluir & np.isfinite(sc)
        aps.append(float(average_precision_score(y[m], sc[m])) if y[m].any() else np.nan)
        prevs.append(float(y[m].mean()))      # AUC-PR de un detector aleatorio = prevalencia
    t_copias = time.perf_counter() - t
    return {"tau": tau, "ap": aps, "prevalencia": prevs, "t_ajuste": t_ajuste, "t_puntuar_val": t_val, "t_copias": t_copias,
            "n_ventanas_entren": (serie.tr[1] - serie.tr[0]) if w == 1 else (serie.tr[1] - serie.tr[0] - w + 1)}


def series_de(conjunto: str, rutas: dict, cfg: dict, datos: dict):
    """Generador de series de un conjunto: NAB, A1, A3, A4 o SMD."""
    if conjunto == "NAB":
        return series_nab(rutas, cfg)
    if conjunto == "SMD":
        return series_smd(rutas, cfg)
    return series_yahoo(rutas, cfg, datos, conjunto)
