"""Marco de seleccion (apartado 4.7): regla de decision y validacion cruzada por series.

Cada conjunto se analiza por separado. Un perfil es (tipo prioritario, recursos). La metrica principal es VUS-PR
en la deteccion general y la tasa de deteccion del tipo en los demas perfiles.

Regla: (1) con recursos limitados se descartan los metodos que superan algun limite por metrica vigilada;
(2) se forma el conjunto equivalente al mejor (diferencia no significativa o menor que el margen);
(3) se ordena por mayor anticipacion, menos falsas alertas por dia y menor inferencia.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from tfm.estadistica import comparar_metodos

METODOS = ["linea_base", "isolation_forest", "extended_isolation_forest", "knn", "lof", "ocsvm", "pca", "autoencoder"]
GENERAL = "general"
TIPOS = ["pico_abrupto", "degradacion_gradual", "fallo_sostenido"]
RECURSOS = ["sin_restriccion", "limitados"]
MIN_SERIES_INFERENCIA = 10     # apartado 4.6: con diez series o menos no se aplican pruebas inferenciales
ALFA = 0.05


@dataclass
class DatosConjunto:
    """Tablas (series x metodos) de un conjunto, por tipo de perfil."""
    nombre: str
    metrica: dict                 # tipo -> DataFrame con la metrica principal
    anticipacion: dict            # tipo -> DataFrame con la mediana por serie, en minutos
    fa_dia: pd.DataFrame          # falsas alertas por dia
    coste: pd.DataFrame           # indice metodo; columnas por metrica vigilada
    series: list = field(default_factory=list)
    tiempo_alerta: pd.DataFrame = None   # fraccion de muestras en falsa alerta (solo la usa la regla revisada)


def coste_por_metrica(coste: pd.DataFrame) -> pd.DataFrame:
    """Medianas entre series de un conjunto, expresadas por metrica vigilada (la memoria es por proceso)."""
    c = coste.copy()
    c["inferencia_ms_ventana"] = c["t_inferencia_ms_por_1000"] / 1000 / c["n_metricas"]
    c["entrenamiento_s"] = c["t_entrenamiento_s"] / c["n_metricas"]
    c["modelo_mb"] = c["tamano_modelo_mb"] / c["n_metricas"]
    c["memoria_proceso_mb"] = c[["memoria_entrenamiento_mb", "memoria_inferencia_mb"]].max(axis=1)
    return c.groupby("metodo")[["inferencia_ms_ventana", "entrenamiento_s", "modelo_mb", "memoria_proceso_mb"]].median()


def estado_limites(coste: pd.DataFrame, limites: dict, factor: float = 1.0) -> pd.DataFrame:
    """True si el metodo cumple cada limite multiplicado por factor; la columna cumple resume los cuatro."""
    est = pd.DataFrame({k: coste[k] <= v * factor for k, v in limites.items()})
    est["cumple"] = est.all(axis=1)
    return est


def significativos_frente_a(X: pd.DataFrame, mejor: str) -> set:
    """Metodos significativamente distintos del mejor segun el apartado 4.6 (Friedman y, si rechaza, Nemenyi y Holm)."""
    X = X[[m for m in METODOS if m in X.columns]].dropna()
    if len(X) <= MIN_SERIES_INFERENCIA or np.allclose(X.to_numpy(), X.to_numpy()[:, [0]]):
        return set()
    res = comparar_metodos(X.to_numpy(), list(X.columns), ALFA)
    p = res["friedman"]["p_F"]
    if not np.isfinite(p) or p >= ALFA:
        return set()
    pares = res["pares"]
    sig = pares[pares["significativo"] & ((pares["a"] == mejor) | (pares["b"] == mejor))]
    return (set(sig["a"]) | set(sig["b"])) - {mejor}


def _orden_desempate(candidatos, ant, fa, inf):
    def clave(m):
        a = ant.get(m, np.nan)
        return (-a if np.isfinite(a) else np.inf, fa.get(m, np.inf), inf.get(m, np.inf), METODOS.index(m))
    return sorted(candidatos, key=clave)


def aplicar_regla(d: DatosConjunto, tipo: str, recursos: str, series, limites: dict, margen: float = 0.05,
                  factor: float = 1.0) -> dict:
    """Aplica los tres pasos con las series indicadas."""
    X = d.metrica[tipo].loc[d.metrica[tipo].index.intersection(series)].dropna()
    estado = estado_limites(d.coste, limites, factor)
    factibles = [m for m in METODOS if m in X.columns and (recursos == "sin_restriccion" or estado.loc[m, "cumple"])]
    medias = X.mean()
    mejor = max(factibles, key=lambda m: (medias[m], -METODOS.index(m)))
    sig = significativos_frente_a(X, mejor)
    equivalentes = [m for m in factibles if m not in sig or abs(medias[mejor] - medias[m]) < margen]
    idx = d.anticipacion[tipo].index.intersection(series)
    ant = d.anticipacion[tipo].loc[idx].median()
    fa = d.fa_dia.loc[d.fa_dia.index.intersection(series)].mean()
    orden = _orden_desempate(equivalentes, ant, fa, d.coste["inferencia_ms_ventana"])
    return {"tipo": tipo, "recursos": recursos, "n_series": len(X), "factibles": factibles, "mejor": mejor,
            "equivalentes": equivalentes, "recomendado": orden[0], "alternativa": orden[1] if len(orden) > 1 else None,
            "medias": medias, "anticipacion": ant, "fa_dia": fa}


def tipos_de(d: DatosConjunto) -> list:
    return [t for t in [GENERAL] + TIPOS if t in d.metrica]


def mejor_unico(d: DatosConjunto, recursos: str, series, limites: dict) -> str:
    """Mejor metodo individual: mayor media, entre los perfiles del conjunto, de la metrica principal."""
    estado = estado_limites(d.coste, limites)
    factibles = [m for m in METODOS if recursos == "sin_restriccion" or estado.loc[m, "cumple"]]
    medias = pd.DataFrame({t: d.metrica[t].loc[d.metrica[t].index.intersection(series)].dropna().mean()
                           for t in tipos_de(d)}).mean(axis=1)
    return max(factibles, key=lambda m: (medias[m], -METODOS.index(m)))


def perdida(X: pd.DataFrame, elegido: str, factibles: list) -> pd.Series:
    """Perdida por serie frente al oraculo, que elige el mejor metodo factible en cada serie."""
    return X[factibles].max(axis=1) - X[elegido]


def particiones(series, n: int, semilla: int) -> list:
    series = sorted(series)
    kf = KFold(n_splits=n, shuffle=True, random_state=semilla)
    return [([series[i] for i in a], [series[i] for i in b]) for a, b in kf.split(series)]


def validar(d: DatosConjunto, limites: dict, n: int = 5, semilla: int = 20260101, margen: float = 0.05,
            regla=None):
    """Validacion cruzada por series. Devuelve una fila por perfil y particion.

    regla: funcion con la firma de aplicar_regla. Por defecto, la regla del protocolo-v1.
    """
    regla = regla or aplicar_regla
    filas = []
    for k, (cons, ev) in enumerate(particiones(d.series, n, semilla)):
        for recursos in RECURSOS:
            unico = mejor_unico(d, recursos, cons, limites)
            for tipo in tipos_de(d):
                r = regla(d, tipo, recursos, cons, limites, margen)
                X = d.metrica[tipo].loc[d.metrica[tipo].index.intersection(ev)].dropna()
                if X.empty:
                    continue
                filas.append({"conjunto": d.nombre, "particion": k, "tipo": tipo, "recursos": recursos,
                              "recomendado": r["recomendado"], "mejor_perfil": r["mejor"], "mejor_unico": unico,
                              "n_eval": len(X), "suma_marco": perdida(X, r["recomendado"], r["factibles"]).sum(),
                              "suma_unico": perdida(X, unico, r["factibles"]).sum(),
                              "suma_mejor_perfil": perdida(X, r["mejor"], r["factibles"]).sum()})
    return pd.DataFrame(filas)


def resumir_validacion(v: pd.DataFrame, min_iguales: int = 4, min_perfiles: float = 0.8):
    """Perdida media por perfil y conjunto, y estabilidad de la recomendacion entre particiones."""
    perfiles = []
    for (c, t, r), g in v.groupby(["conjunto", "tipo", "recursos"]):
        conteo = g["recomendado"].value_counts()
        n = g["n_eval"].sum()
        perfiles.append({"conjunto": c, "tipo": t, "recursos": r, "n_particiones": len(g), "n_eval": n,
                         "perdida_marco": g["suma_marco"].sum() / n, "perdida_unico": g["suma_unico"].sum() / n,
                         "perdida_mejor_perfil": g["suma_mejor_perfil"].sum() / n, "recomendacion_modal": conteo.index[0],
                         "veces_modal": int(conteo.iloc[0]), "estable": bool(conteo.iloc[0] >= min_iguales)})
    p = pd.DataFrame(perfiles)
    conjuntos = []
    for c, g in p.groupby("conjunto"):
        pm, pu = g["perdida_marco"].mean(), g["perdida_unico"].mean()
        fr = g["estable"].mean()
        conjuntos.append({"conjunto": c, "n_perfiles": len(g), "perdida_marco": pm, "perdida_unico": pu,
                          "perdida_mejor_perfil": g["perdida_mejor_perfil"].mean(), "criterio_perdida": bool(pm < pu),
                          "fraccion_estable": fr, "criterio_estabilidad": bool(fr >= min_perfiles),
                          "valido": bool(pm < pu and fr >= min_perfiles)})
    return p, pd.DataFrame(conjuntos)


def dominados(medias: pd.Series, inferencia: pd.Series, candidatos: list) -> set:
    """Metodos superados por otro en deteccion y en inferencia (al menos igual en ambas y mejor en una)."""
    out = set()
    for a in candidatos:
        for b in candidatos:
            if a != b and medias[b] >= medias[a] and inferencia[b] <= inferencia[a] and \
                    (medias[b] > medias[a] or inferencia[b] < inferencia[a]):
                out.add(a)
                break
    return out


# ---------------------------------------------------------------- regla de decision final (revision 2)
# Cambios respecto al protocolo-v1, decididos el 2026-11-23 a raiz de la revision del director:
#   (2) la equivalencia se demuestra con una prueba de no inferioridad con margen, no con la falta de significacion;
#   (3) se quitan los metodos dominados en deteccion e inferencia antes del desempate;
#   (4) el desempate usa la fraccion de muestras en falsa alerta en lugar de las falsas alertas por dia.
# El orden del desempate (anticipacion, alertas, inferencia) y el resto de pasos no cambian.

def no_inferiores(X: pd.DataFrame, mejor: str, candidatos: list, margen: float, alfa: float = ALFA,
                  replicas: int = 10000, semilla: int = 0) -> tuple:
    """Metodos no inferiores al mejor con un margen, con remuestreo pareado de series y correccion de Holm.

    Para cada candidato m se contrasta H0: media(X_mejor - X_m) >= margen frente a H1: media < margen. Las replicas
    remuestrean series completas con reemplazamiento y son las mismas para todos los metodos. El valor p unilateral es
    (1 + #{media* >= margen}) / (replicas + 1). Con diez series o menos no se hace inferencia y solo queda el mejor.
    Devuelve (conjunto de no inferiores sin incluir al mejor, DataFrame con diferencia, limite superior y p).
    """
    X = X[[m for m in METODOS if m in X.columns]].dropna()
    otros = [m for m in candidatos if m != mejor]
    filas = []
    if len(X) <= MIN_SERIES_INFERENCIA or not otros:
        for m in otros:
            filas.append({"metodo": m, "diferencia": float((X[mejor] - X[m]).mean()) if len(X) else np.nan,
                          "limite_superior": np.nan, "p": np.nan, "p_holm": np.nan, "no_inferior": False})
        return set(), pd.DataFrame(filas, columns=["metodo", "diferencia", "limite_superior", "p", "p_holm",
                                                   "no_inferior"])
    rng = np.random.default_rng(semilla)
    idx = rng.integers(0, len(X), size=(replicas, len(X)))
    p_val = {}
    for m in otros:
        dif = (X[mejor] - X[m]).to_numpy(dtype=float)
        medias = dif[idx].mean(axis=1)
        p_val[m] = (1 + int((medias >= margen).sum())) / (replicas + 1)
        filas.append({"metodo": m, "diferencia": float(dif.mean()),
                      "limite_superior": float(np.quantile(medias, 1 - alfa)), "p": p_val[m]})
    # Holm: se ordenan los p de menor a mayor y se rechaza mientras p_(i) <= alfa / (k - i)
    orden = sorted(otros, key=lambda m: (p_val[m], METODOS.index(m)))
    k = len(orden)
    rechaza, ajustado, previo = {}, {}, 0.0
    seguir = True
    for i, m in enumerate(orden):
        ajustado[m] = min(1.0, max(previo, (k - i) * p_val[m]))
        previo = ajustado[m]
        seguir = seguir and p_val[m] <= alfa / (k - i)
        rechaza[m] = seguir
    for f in filas:
        f["p_holm"] = ajustado[f["metodo"]]
        f["no_inferior"] = bool(rechaza[f["metodo"]])
    return {m for m in otros if rechaza[m]}, pd.DataFrame(filas)


def aplicar_regla_revisada(d: DatosConjunto, tipo: str, recursos: str, series, limites: dict, margen: float = 0.05,
                           factor: float = 1.0, replicas: int = 10000, semilla: int = 0) -> dict:
    """Regla revisada: limites, no inferioridad, filtro de Pareto y desempate con el tiempo en falsa alerta."""
    X = d.metrica[tipo].loc[d.metrica[tipo].index.intersection(series)].dropna()
    estado = estado_limites(d.coste, limites, factor)
    factibles = [m for m in METODOS if m in X.columns and (recursos == "sin_restriccion" or estado.loc[m, "cumple"])]
    medias = X.mean()
    mejor = max(factibles, key=lambda m: (medias[m], -METODOS.index(m)))
    noinf, tabla = no_inferiores(X, mejor, factibles, margen, ALFA, replicas, semilla)
    equivalentes = [m for m in factibles if m == mejor or m in noinf]
    inferencia = d.coste["inferencia_ms_ventana"]
    dom = dominados(medias, inferencia, factibles)
    candidatos = [m for m in equivalentes if m not in dom] or [mejor]
    idx = d.anticipacion[tipo].index.intersection(series)
    ant = d.anticipacion[tipo].loc[idx].median()
    ta = d.tiempo_alerta.loc[d.tiempo_alerta.index.intersection(series)].mean()
    orden = _orden_desempate(candidatos, ant, ta, inferencia)
    return {"tipo": tipo, "recursos": recursos, "n_series": len(X), "factibles": factibles, "mejor": mejor,
            "equivalentes": equivalentes, "candidatos": candidatos, "dominados": sorted(dom),
            "recomendado": orden[0], "alternativa": orden[1] if len(orden) > 1 else None, "medias": medias,
            "anticipacion": ant, "tiempo_alerta": ta, "no_inferioridad": tabla,
            "fa_dia": d.fa_dia.loc[d.fa_dia.index.intersection(series)].mean()}
