"""Preprocesamiento causal: imputacion, particiones, escalado robusto y ventanas.

Regla general (apartado 4.2): el resultado en el instante t solo depende de
observaciones en t o antes de t. Nada se calcula con datos de validacion o prueba.
"""
import numpy as np


def imputar_causal(x, max_hueco: int = 5) -> np.ndarray:
    """Rellena huecos repitiendo la ultima observacion disponible.

    Es causal: en cada hueco solo se rellenan las primeras `max_hueco` muestras, porque
    la longitud total del hueco no se conoce hasta ver el futuro. Las muestras restantes
    quedan en NaN y las ventanas que las contienen no se puntuan. Ningun conjunto del
    protocolo tiene valores faltantes (comprobado en la etapa 2), asi que no tiene efecto.
    """
    x = np.array(x, dtype=float, copy=True)
    forma = x.shape
    x = x.reshape(len(x), -1)
    for j in range(x.shape[1]):
        col = x[:, j]
        ultimo, racha = np.nan, 0
        for i in range(len(col)):
            if np.isnan(col[i]):
                racha += 1
                if racha <= max_hueco and not np.isnan(ultimo):
                    col[i] = ultimo
            else:
                ultimo, racha = col[i], 0
    return x.reshape(forma)


def particionar_fracciones(x, fracciones=(0.30, 0.20, 0.50)):
    """Particion cronologica en entrenamiento, validacion y prueba (NAB y Yahoo)."""
    n = len(x)
    k1 = int(n * fracciones[0])
    k2 = int(n * (fracciones[0] + fracciones[1]))
    return x[:k1], x[k1:k2], x[k2:]


def particionar_smd(entrenamiento, prueba, frac_entren: float = 0.80):
    """SMD: el 80 % inicial de su entrenamiento original, el 20 % final como validacion."""
    k = int(len(entrenamiento) * frac_entren)
    return entrenamiento[:k], entrenamiento[k:], prueba


class EscaladorRobusto:
    """Escalado con mediana e IQR calculados solo en entrenamiento; IQR nulo -> escala 1."""

    def fit(self, x):
        x = np.asarray(x, dtype=float)
        self.mediana_ = np.nanmedian(x, axis=0)
        q75, q25 = np.nanpercentile(x, [75, 25], axis=0)
        iqr = q75 - q25
        self.escala_ = np.where(iqr > 0, iqr, 1.0)
        return self

    def transform(self, x):
        return (np.asarray(x, dtype=float) - self.mediana_) / self.escala_


def ventanas_causales(x, w: int, previo=None):
    """Ventanas deslizantes que terminan en cada instante.

    Devuelve (W, idx): W tiene una fila por ventana, con las w observaciones en orden
    temporal y las dimensiones aplanadas (w * d columnas); idx[k] es la posicion en x
    del ultimo instante de la ventana k. `previo` aporta como contexto las w - 1
    observaciones finales del tramo anterior, que pertenecen al pasado. Las ventanas que
    no tienen contexto completo o contienen NaN se descartan.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    n_prev = 0
    if previo is not None and len(previo) > 0 and w > 1:
        p = np.asarray(previo, dtype=float)
        p = p[:, None] if p.ndim == 1 else p
        p = p[-(w - 1):]
        n_prev = len(p)
        x = np.vstack([p, x])
    if len(x) < w:
        return np.empty((0, w * x.shape[1])), np.empty(0, dtype=int)
    v = np.lib.stride_tricks.sliding_window_view(x, w, axis=0)      # (m, d, w)
    W = v.transpose(0, 2, 1).reshape(v.shape[0], -1)               # (m, w * d), orden temporal
    idx = np.arange(w - 1, len(x)) - n_prev
    ok = (idx >= 0) & ~np.isnan(W).any(axis=1)
    return W[ok], idx[ok]
