"""Medicion del coste computacional (apartado 4.5): entrenamiento, inferencia, memoria y tamano del modelo.

Debe ejecutarse con el equipo sin otra carga y con un unico hilo (scripts/11_coste.py lo fija).
Cada medicion se repite y se informa de la mediana. La memoria es el pico de memoria residente del
proceso por encima de la que tenia antes de la operacion.
"""
import os
import pickle
import tempfile
import threading
import time

import numpy as np
import psutil


class PicoMemoria:
    """Mide el pico de memoria residente (MB) por encima del nivel inicial mientras dura el bloque."""

    def __init__(self, intervalo: float = 0.002):
        self.intervalo, self._proc = intervalo, psutil.Process()

    def __enter__(self):
        self._base = self._proc.memory_info().rss
        self._pico = self._base
        self._fin = threading.Event()
        self._hilo = threading.Thread(target=self._vigilar, daemon=True)
        self._hilo.start()
        return self

    def _vigilar(self):
        while not self._fin.is_set():
            self._pico = max(self._pico, self._proc.memory_info().rss)
            time.sleep(self.intervalo)

    def __exit__(self, *args):
        self._fin.set()
        self._hilo.join()
        self._pico = max(self._pico, self._proc.memory_info().rss)

    @property
    def mb(self) -> float:
        return (self._pico - self._base) / 1e6


def tamano_modelo_mb(det) -> float:
    """Tamano del modelo serializado: archivo .keras para el autoencoder y pickle para el resto."""
    if hasattr(det, "m_") and det.__class__.__name__ == "AutoencoderDet":
        with tempfile.TemporaryDirectory() as d:
            ruta = os.path.join(d, "m.keras")
            det.m_.save(ruta)
            return os.path.getsize(ruta) / 1e6
    return len(pickle.dumps(det)) / 1e6


def medir_coste(crear_detector, ajustar, puntuar, repeticiones: int = 5) -> dict:
    """crear_detector() -> detector nuevo; ajustar(det) entrena; puntuar(det) -> numero de ventanas puntuadas."""
    t_ent, m_ent = [], []
    det = None
    for _ in range(repeticiones):
        det = crear_detector()
        with PicoMemoria() as pm:
            t = time.perf_counter()
            ajustar(det)
            t_ent.append(time.perf_counter() - t)
        m_ent.append(pm.mb)
    t_inf, m_inf, n = [], [], 0
    puntuar(det)                                       # calentamiento
    for _ in range(repeticiones):
        with PicoMemoria() as pm:
            t = time.perf_counter()
            n = puntuar(det)
            t_inf.append(time.perf_counter() - t)
        m_inf.append(pm.mb)
    return {"t_entrenamiento_s": float(np.median(t_ent)), "memoria_entrenamiento_mb": float(np.median(m_ent)),
            "t_inferencia_ms_por_1000": float(np.median(t_inf)) / max(n, 1) * 1e6,
            "memoria_inferencia_mb": float(np.median(m_inf)), "tamano_modelo_mb": tamano_modelo_mb(det),
            "n_ventanas_inferencia": int(n)}
