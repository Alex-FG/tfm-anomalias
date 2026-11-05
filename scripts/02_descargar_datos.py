"""Etapa 2a: descarga NAB y SMD en el commit fijado en configs/datos.yaml.

Es reanudable: los archivos que ya existen no se vuelven a descargar. Al final
verifica los conteos y guarda un manifiesto con suma de comprobacion en
results/manifiestos/ (solo hashes, sin datos).

Uso (en Anaconda Prompt, con el entorno tfm activo):
    python scripts/02_descargar_datos.py
"""
import json
import shutil
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from tfm.config import RAIZ, cargar_rutas, cargar_yaml
from tfm.datos import NAB_EXTRA, SMD_MAQUINAS
from tfm.utiles import sha256


def pedir(url: str, intentos: int = 4) -> bytes:
    for i in range(intentos):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "tfm-anomalias"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as e:  # reintento simple ante fallos de red
            if i == intentos - 1:
                raise
            print(f"  reintento {i + 1} por {e}")
            time.sleep(2 * (i + 1))


def commit_completo(repo: str, prefijo: str) -> str:
    datos = json.loads(pedir(f"https://api.github.com/repos/{repo}/commits/{prefijo}"))
    return datos["sha"]


def bajar(repo: str, sha: str, ruta_repo: str, destino: Path) -> Path:
    if destino.exists() and destino.stat().st_size > 0:
        return destino
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_bytes(pedir(f"https://raw.githubusercontent.com/{repo}/{sha}/{ruta_repo}"))
    return destino


def main() -> None:
    cfg = cargar_yaml("datos.yaml")
    rutas = cargar_rutas()
    manifiesto = {"fecha_descarga_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    # ---- NAB
    repo = "numenta/NAB"
    sha = commit_completo(repo, str(cfg["nab"]["commit"]))
    destino = Path(rutas["nab"])
    listado = json.loads(pedir(f"https://api.github.com/repos/{repo}/contents/data/realAWSCloudwatch?ref={sha}"))
    archivos = [f"data/realAWSCloudwatch/{x['name']}" for x in listado if x["name"].endswith(".csv")]
    archivos += [f"data/{n}" for n in NAB_EXTRA]
    archivos += ["labels/combined_labels.json", "labels/combined_windows.json"]
    print(f"NAB commit {sha[:10]}: {len(archivos)} archivos")
    hashes = {}
    for a in archivos:
        hashes[a] = sha256(bajar(repo, sha, a, destino / a))
    manifiesto["nab"] = {"repositorio": repo, "commit": sha, "sha256": hashes}

    # ---- SMD
    repo = "NetManAIOps/OmniAnomaly"
    sha = commit_completo(repo, str(cfg["smd"]["commit"]))
    destino = Path(rutas["smd"])
    hashes = {}
    print(f"SMD commit {sha[:10]}: {len(SMD_MAQUINAS) * 4} archivos (cientos de MB, puede tardar)")
    for m in SMD_MAQUINAS:
        for carpeta in ("train", "test", "test_label", "interpretation_label"):
            a = f"ServerMachineDataset/{carpeta}/{m}.txt"
            hashes[a] = sha256(bajar(repo, sha, a, destino / a))
    manifiesto["smd"] = {"repositorio": repo, "commit": sha, "sha256": hashes}

    # ---- verificacion de conteos
    n_nab = len(list((Path(rutas["nab"]) / "data").rglob("*.csv")))
    n_smd = len(list((Path(rutas["smd"]) / "ServerMachineDataset" / "test").glob("*.txt")))
    print(f"NAB series: {n_nab} (esperado 19)   SMD servidores: {n_smd} (esperado 28)")
    assert n_nab == 19 and n_smd == 28, "los conteos no coinciden"

    salida = RAIZ / "results" / "manifiestos"
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "nab_smd.json").write_text(json.dumps(manifiesto, indent=1), encoding="utf-8")

    # ---- copia del manifiesto de Yahoo (solo hashes), si existe
    origen = Path(rutas["yahoo"]) / "manifiesto_descarga.json"
    if origen.exists():
        shutil.copy(origen, salida / "yahoo.json")
        print("Manifiesto de Yahoo copiado a results/manifiestos/yahoo.json")
    print("Manifiestos guardados en", salida)
    print("Actualiza en configs/datos.yaml el commit completo y la fecha de descarga")


if __name__ == "__main__":
    main()
