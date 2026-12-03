"""Lanza en paralelo las ejecuciones largas de la revision 2 (un proceso por conjunto y parte, un hilo cada uno).

Uso:
    python scripts/lanzar_revision2.py hiperparametros     (E4: 10 procesos, unos 70 a 90 minutos)
    python scripts/lanzar_revision2.py sinteticas          (E5b: 2 procesos, unos 60 minutos)

Antes: cerrar VMware y Ollama. No lanzar a la vez que la medicion de coste (scripts/11_coste.py).
Cada proceso escribe su registro en <resultados_brutos>/logs. Si se interrumpe, se vuelve a lanzar el mismo comando
y continua donde quedo. Al terminar, ejecutar la parte resumen que indica el mensaje final.
"""
import subprocess
import sys
import time
from pathlib import Path

from tfm.config import RAIZ, cargar_rutas

N_SERIES = {"SMD": 28, "A3": 100, "A4": 100, "A1": 67, "NAB": 19}
TAREAS = {
    "hiperparametros": [("19_revision_hiperparametros.py", c, p, Path("revision2/hiperparametros") / p / c)
                        for c in N_SERIES for p in ("validacion", "prueba")],
    "sinteticas": [("20_sensibilidad_sinteticas.py", c, None, Path("revision2/sinteticas") / c) for c in ("SMD", "NAB")],
}
RESUMEN = {"hiperparametros": "python scripts/19_revision_hiperparametros.py --parte resumen",
           "sinteticas": "python scripts/20_sensibilidad_sinteticas.py --parte resumen"}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in TAREAS:
        sys.exit(__doc__)
    etapa = sys.argv[1]
    base = Path(cargar_rutas()["resultados_brutos"])
    (base / "logs").mkdir(parents=True, exist_ok=True)
    procesos = {}
    for script, c, parte, carpeta in TAREAS[etapa]:
        nombre = f"{c}_{parte}" if parte else c
        log = open(base / "logs" / f"revision2_{etapa}_{nombre}.log", "a", encoding="utf-8")
        cmd = [sys.executable, str(RAIZ / "scripts" / script), "--conjunto", c] + (["--parte", parte] if parte else [])
        procesos[nombre] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=RAIZ), c, carpeta)
    inicio = time.time()
    while True:
        estado = []
        for nombre, (p, c, carpeta) in procesos.items():
            hechos = len(list((base / carpeta).glob("*.json")))
            estado.append(f"{nombre} {hechos}/{N_SERIES[c]}")
        vivos = [n for n, (p, _, _) in procesos.items() if p.poll() is None]
        print(f"[{(time.time() - inicio) / 60:5.0f} min] " + "  ".join(estado)
              + (f"  en marcha: {len(vivos)}" if vivos else "  TERMINADO"), flush=True)
        if not vivos:
            break
        time.sleep(60)
    fallos = [n for n, (p, _, _) in procesos.items() if p.returncode]
    if fallos:
        print("Procesos con error (revisa los registros en logs):", fallos)
    else:
        print("Siguiente paso:", RESUMEN[etapa])


if __name__ == "__main__":
    main()
