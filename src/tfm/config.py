"""Lectura de la configuracion y de las rutas locales."""
from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parents[2]
CONFIGS = RAIZ / "configs"


def cargar_yaml(nombre: str) -> dict:
    with (CONFIGS / nombre).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def cargar_rutas() -> dict:
    """Usa configs/rutas.local.yaml si existe; si no, el ejemplo."""
    local = CONFIGS / "rutas.local.yaml"
    if local.exists():
        return cargar_yaml("rutas.local.yaml")
    print("AVISO: no existe configs/rutas.local.yaml; se usan las rutas del ejemplo")
    return cargar_yaml("rutas.ejemplo.yaml")
