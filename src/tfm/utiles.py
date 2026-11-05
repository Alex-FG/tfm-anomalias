"""Funciones auxiliares sin dependencias del proyecto."""
import hashlib
import re
from pathlib import Path

import numpy as np


def segmentos(y) -> list:
    """Segmentos consecutivos de unos como lista de (inicio, fin), ambos inclusivos."""
    y = np.asarray(y).astype(bool)
    if not y.any():
        return []
    d = np.diff(np.concatenate(([0], y.astype(int), [0])))
    ini = np.where(d == 1)[0]
    fin = np.where(d == -1)[0] - 1
    return list(zip(ini.tolist(), fin.tolist()))


def clave_natural(texto) -> list:
    """Orden natural: TS2 antes que TS10."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(texto))]


def sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with Path(ruta).open("rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()
