"""Revision 2: manifiesto de reproducibilidad de los analisis posteriores al protocolo-v1.

Registra el commit, las versiones de las librerias y las sumas SHA-256 de la configuracion, del codigo y de todos
los archivos de results/revision2 en results/manifiestos/revision_2.json. Ejecutar al final, con todo confirmado
en Git, y despues crear la etiqueta revision-2 (el script imprime los comandos).

Uso:
    python scripts/24_manifiesto_revision2.py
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
        print("ATENCION: hay cambios sin confirmar. Haz commit antes de generar el manifiesto:\n" + sucio)
        return
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=RAIZ).stdout.strip()
    archivos = [CONFIGS / "protocolo.yaml", CONFIGS / "revision_2.yaml", CONFIGS / "datos.yaml"] \
        + sorted((RAIZ / "src" / "tfm").glob("*.py")) + sorted((RAIZ / "scripts").glob("*.py")) \
        + sorted(p for p in (RAIZ / "results" / "revision2").rglob("*") if p.is_file())
    manifiesto = {
        "fecha_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit_base": commit,
        "protocolo": "protocolo-v1 (resultados principales) + revision-2 (analisis posteriores)",
        "versiones": versiones(),
        "sha256": {str(p.relative_to(RAIZ)).replace("\\", "/"): sha256(p) for p in archivos},
    }
    destino = RAIZ / "results" / "manifiestos" / "revision_2.json"
    destino.write_text(json.dumps(manifiesto, indent=1), encoding="utf-8")
    print("Manifiesto guardado en", destino, f"({len(archivos)} archivos)")
    print("Siguientes pasos, uno por uno:")
    print("  git add results/manifiestos/revision_2.json")
    print('  git commit -m "Manifiesto de la revision 2"')
    print('  git tag -a revision-2 -m "Regla de decision final y comprobaciones anadidas"')
    print("  git push")
    print("  git push origin revision-2")


if __name__ == "__main__":
    main()
