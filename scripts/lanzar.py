"""Lanza una etapa para varios conjuntos en paralelo (un proceso por conjunto, un hilo cada uno).

Uso:
    python scripts/lanzar.py seleccion            (etapa 9)
    python scripts/lanzar.py prueba               (etapa 10)
    python scripts/lanzar.py seleccion NAB,A1     (solo algunos conjuntos)

Cada proceso escribe su registro en <resultados_brutos>/logs. La ventana muestra el progreso cada
minuto. Si se interrumpe, se vuelve a lanzar el mismo comando y continua donde quedo.
"""
import subprocess
import sys
import time
from pathlib import Path

from tfm.config import RAIZ, cargar_rutas

N_SERIES = {"SMD": 28, "A3": 100, "A4": 100, "A1": 67, "NAB": 19}       # SMD primero: es el mas largo
SCRIPT = {"seleccion": "07_seleccion.py", "prueba": "08_ejecutar_prueba.py"}
EXTENSION = {"seleccion": "json", "prueba": "joblib"}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in SCRIPT:
        sys.exit(__doc__)
    etapa = sys.argv[1]
    conjuntos = sys.argv[2].split(",") if len(sys.argv) > 2 else list(N_SERIES)
    base = Path(cargar_rutas()["resultados_brutos"])
    (base / "logs").mkdir(parents=True, exist_ok=True)
    procesos = {}
    for c in conjuntos:
        log = open(base / "logs" / f"{etapa}_{c}.log", "a", encoding="utf-8")
        procesos[c] = subprocess.Popen([sys.executable, str(RAIZ / "scripts" / SCRIPT[etapa]), "--conjunto", c],
                                       stdout=log, stderr=subprocess.STDOUT, cwd=RAIZ)
    inicio = time.time()
    while True:
        hechos = {c: len(list((base / etapa / c).glob(f"*.{EXTENSION[etapa]}"))) for c in conjuntos}
        vivos = [c for c, p in procesos.items() if p.poll() is None]
        minutos = (time.time() - inicio) / 60
        print(f"[{minutos:5.0f} min] " + "   ".join(f"{c} {hechos[c]}/{N_SERIES[c]}" for c in conjuntos)
              + (f"   en marcha: {','.join(vivos)}" if vivos else "   TERMINADO"), flush=True)
        if not vivos:
            break
        time.sleep(60)
    fallos = [c for c, p in procesos.items() if p.returncode]
    if fallos:
        print("Procesos con error (revisa los registros en logs):", fallos)


if __name__ == "__main__":
    main()
