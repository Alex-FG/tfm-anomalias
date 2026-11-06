"""Generador de anomalias sinteticas (apartado 4.4, Tabla 9).

Una anomalia por copia de la serie. La amplitud se expresa en sigma_loc, una desviacion
robusta local calculada con las 2 * w_eval muestras anteriores al punto de insercion.
Las posiciones respetan una separacion minima de w_eval muestras respecto a cualquier
anomalia etiquetada y dejan w_eval muestras posteriores para la ventana de deteccion.
"""
import numpy as np

TIPOS = ("pico_abrupto", "degradacion_gradual", "fallo_sostenido")


def escala_robusta(x) -> np.ndarray:
    """1,4826 * MAD por columna; si MAD = 0, 1,2533 * desviacion absoluta media; si no, 1."""
    x = np.asarray(x, dtype=float).reshape(len(x), -1)
    med = np.median(x, axis=0)
    mad = np.median(np.abs(x - med), axis=0)
    dam = np.mean(np.abs(x - x.mean(axis=0)), axis=0) * 1.2533
    return np.where(mad > 0, 1.4826 * mad, np.where(dam > 0, dam, 1.0))


def sigma_local(x, p: int, w_eval: int) -> np.ndarray:
    """sigma_loc de cada metrica con las 2 * w_eval muestras anteriores a p."""
    return escala_robusta(np.asarray(x, dtype=float).reshape(len(x), -1)[p - 2 * w_eval: p])


def dilatar(mascara, margen: int):
    """Marca como ocupadas las muestras a distancia <= margen de alguna anomalia."""
    m = np.asarray(mascara).astype(bool)
    ocupada = np.zeros(len(m), dtype=bool)
    for i in np.flatnonzero(m):
        ocupada[max(0, i - margen): i + margen + 1] = True
    return ocupada


def _longitud_total(tipo: str, parametros: dict, rng) -> tuple:
    """Sortea la forma y devuelve (longitud_total, datos de la forma)."""
    if tipo == "pico_abrupto":
        a, b = parametros["duracion"]
        return int(rng.integers(a, b + 1)), {}
    if tipo == "degradacion_gradual":
        a, b = parametros["rampa"]
        lr = int(rng.integers(a, b + 1))
        return lr + lr // 2, {"rampa": lr}
    a, b = parametros["duracion"]
    return int(rng.integers(a, b + 1)), {}


def _limites_longitud(tipo: str, parametros: dict) -> tuple:
    if tipo == "degradacion_gradual":
        a, b = parametros["rampa"]
        return a + a // 2, b + b // 2
    a, b = parametros["duracion"]
    return a, b


def _posiciones_validas(libre, longitud: int):
    """Inicios p tales que libre[p : p + longitud] es todo verdadero."""
    c = np.concatenate(([0], np.cumsum(libre.astype(int))))
    n = len(libre) - longitud + 1
    if n <= 0:
        return np.empty(0, dtype=int)
    return np.flatnonzero(c[longitud: longitud + n] - c[:n] == longitud)


def generar_especificaciones(x, etiqueta, region, tipo: str, cfg: dict, w_eval: int,
                             semilla: int, serie_id: int, n_copias: int = None) -> list:
    """Especificaciones (una por copia) de anomalias de `tipo` dentro de `region = (a, b)`.

    x: serie ya escalada, forma (n,) o (n, d). etiqueta: vector 0/1 de anomalias etiquetadas
    (usar ceros si no hay). Devuelve una lista con tantos diccionarios como copias; las
    series que no admiten la anomalia minima devuelven una lista vacia.
    """
    cfg_a = cfg["anomalias_sinteticas"]
    parametros = cfg_a["tipos"][tipo]
    n_copias = n_copias or cfg_a["por_tipo_y_serie"]
    x = np.asarray(x, dtype=float)
    x2 = x.reshape(len(x), -1)
    n, d = x2.shape
    a, b = region
    rng = np.random.default_rng(np.random.SeedSequence(
        [semilla, serie_id, TIPOS.index(tipo), a, b]))

    ocupada = dilatar(etiqueta, w_eval)
    libre = ~ocupada
    libre[: max(a, 2 * w_eval)] = False          # contexto para sigma_loc y tramo de la region
    libre[b - w_eval:] = False                   # margen posterior para la ventana de deteccion
    if d > 1:
        variables = np.flatnonzero(x2[a:b].std(axis=0) > 0)
    else:
        variables = np.array([0])
    lmin, _ = _limites_longitud(tipo, parametros)
    if len(_posiciones_validas(libre, lmin)) == 0 or len(variables) == 0:
        return []

    especificaciones = []
    for i in range(n_copias):
        for _ in range(50):
            longitud, forma = _longitud_total(tipo, parametros, rng)
            validas = _posiciones_validas(libre, longitud)
            if len(validas):
                break
            # no cabe la duracion sorteada: se vuelve a sortear dentro de lo admisible
        else:
            return especificaciones
        p = int(rng.choice(validas))
        k = 1 if d == 1 else int(rng.integers(cfg_a["smd_metricas_afectadas"][0],
                                              cfg_a["smd_metricas_afectadas"][1] + 1))
        metricas = sorted(rng.choice(variables, size=min(k, len(variables)), replace=False).tolist())
        signo = rng.choice([-1.0, 1.0], size=len(metricas))
        sigma = sigma_local(x2, p, w_eval)[metricas]
        spec = {"tipo": tipo, "subtipo": None, "t_ini": p, "t_fin": p + longitud - 1, "longitud": longitud,
                "metricas": metricas, "signo": signo.tolist(), "sigma_loc": sigma.tolist(),
                "t_imp": None, "copia": i, "serie_id": serie_id}
        if tipo == "pico_abrupto":
            spec["amplitud"] = float(rng.uniform(*parametros["amplitud"]))
        elif tipo == "degradacion_gradual":
            spec["amplitud"] = float(rng.uniform(*parametros["amplitud_max"]))
            spec["rampa"] = forma["rampa"]
            spec["t_imp"] = {str(s): tiempo_de_impacto(spec["amplitud"], forma["rampa"], p, s)
                             for s in (3, cfg_a["impacto_sigma"], 5)}
        else:
            spec["subtipo"] = "cambio_nivel" if i < n_copias // 2 else "congelada"
            spec["amplitud"] = float(rng.uniform(*parametros["amplitud"])) if spec["subtipo"] == "cambio_nivel" else 0.0
        especificaciones.append(spec)
    return especificaciones


def tiempo_de_impacto(amplitud_max: float, rampa: int, t_ini: int, nivel: float) -> int:
    """Primer instante en que la desviacion inyectada alcanza `nivel` sigma_loc."""
    k = np.arange(rampa)
    desviacion = amplitud_max * (k + 1) / rampa
    return int(t_ini + np.flatnonzero(desviacion >= nivel)[0])


def aplicar(x, spec: dict):
    """Devuelve una copia de x con la anomalia inyectada."""
    x = np.array(x, dtype=float, copy=True)
    y = x.reshape(len(x), -1)
    p, f = spec["t_ini"], spec["t_fin"]
    for m, s, sg in zip(spec["metricas"], spec["signo"], spec["sigma_loc"]):
        if spec["tipo"] == "pico_abrupto" or spec["subtipo"] == "cambio_nivel":
            y[p: f + 1, m] += s * spec["amplitud"] * sg
        elif spec["tipo"] == "degradacion_gradual":
            lr = spec["rampa"]
            k = np.arange(f - p + 1)
            nivel = np.where(k < lr, spec["amplitud"] * (k + 1) / lr, spec["amplitud"])
            y[p: f + 1, m] += s * nivel * sg
        else:                                    # metrica congelada: repite el ultimo valor previo
            y[p: f + 1, m] = y[p - 1, m]
    return y.reshape(x.shape)
