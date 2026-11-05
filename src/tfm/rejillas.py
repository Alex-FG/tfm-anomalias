"""Rejillas de hiperparametros: 12 configuraciones por algoritmo y conjunto (apartado 4.3)."""
import itertools

# Claves de cada rejilla en configs/protocolo.yaml (el resto de claves son constantes)
CLAVES = {
    "isolation_forest": ["n_estimators", "max_samples"],
    "extended_isolation_forest": ["ndim", "ntrees"],
    "knn": ["k"],
    "lof": ["k"],
    "ocsvm": ["nu", "gamma"],
    "pca": ["varianza_retenida"],
    "autoencoder": ["dim_latente", "tasa_aprendizaje"],
}


def configuraciones(metodo: str, conjunto: str, cfg: dict) -> list:
    """Lista de diccionarios con la longitud de ventana `w` y los hiperparametros."""
    h = cfg["hiperparametros"][metodo]
    claves = CLAVES[metodo]
    salida = []
    for w in cfg["rejilla_ventana"][conjunto]:
        for valores in itertools.product(*[h[c] for c in claves]):
            d = dict(zip(claves, valores))
            d["w"] = w
            salida.append(d)
    return salida
