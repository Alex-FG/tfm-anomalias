"""Etapa 8: registra el estado del protocolo antes de tocar el tramo de prueba.

Guarda las sumas de comprobacion de la configuracion y del codigo, las versiones de las
librerias y el commit actual en results/manifiestos/protocolo_v1.json. Despues hay que hacer
commit y crear la etiqueta protocolo-v1 (el script imprime los comandos).

Uso:
    python scripts/congelar_protocolo.py
"""
import json
import subprocess
from datetime import datetime, timezone

from tfm.config import CONFIGS, RAIZ
from tfm.entorno import versiones
from tfm.utiles import sha256


def main() -> None:
    sucio = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=RAIZ).stdout.strip()
    if sucio:
        print("ATENCION: hay cambios sin confirmar. Haz commit antes de congelar:\n" + sucio)
        return
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=RAIZ).stdout.strip()
    archivos = [CONFIGS / "protocolo.yaml", CONFIGS / "datos.yaml"] + sorted((RAIZ / "src" / "tfm").glob("*.py")) \
        + sorted((RAIZ / "scripts").glob("*.py"))
    manifiesto = {
        "fecha_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit_base": commit,
        "versiones": versiones(),
        "sha256": {str(p.relative_to(RAIZ)).replace("\\", "/"): sha256(p) for p in archivos},
    }
    destino = RAIZ / "results" / "manifiestos" / "protocolo_v1.json"
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(manifiesto, indent=1), encoding="utf-8")
    print("Manifiesto guardado en", destino)
    print("Siguientes pasos, uno por uno:")
    print('  git add .')
    print('  git commit -m "Congelacion del protocolo v1"')
    print('  git tag -a protocolo-v1 -m "Protocolo congelado antes de ejecutar en el tramo de prueba"')
    print('  git push')
    print('  git push origin protocolo-v1')


if __name__ == "__main__":
    main()
