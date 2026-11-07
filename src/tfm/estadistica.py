"""Analisis estadistico por conjunto (apartado 4.6): la serie es la unidad experimental.

Friedman con la correccion de Iman y Davenport, Nemenyi con diferencia critica y Wilcoxon
con correccion de Holm (Demsar, 2006; Benavoli et al., 2016). X es una matriz (series, metodos)
donde un valor mayor es mejor; si la metrica es de coste, se pasa con signo cambiado.
"""
import itertools

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


def rangos(X) -> np.ndarray:
    """Rango de cada metodo en cada serie (1 = mejor); los empates reciben el rango medio."""
    return np.apply_along_axis(lambda f: stats.rankdata(-f), 1, np.asarray(X, dtype=float))


def friedman_iman_davenport(X) -> dict:
    X = np.asarray(X, dtype=float)
    N, k = X.shape
    R = rangos(X).mean(axis=0)
    chi2, p_chi2 = stats.friedmanchisquare(*[X[:, j] for j in range(k)])        # con correccion de empates
    denom = N * (k - 1) - chi2
    F = (N - 1) * chi2 / denom if denom > 0 else np.inf
    p_F = float(stats.f.sf(F, k - 1, (k - 1) * (N - 1))) if np.isfinite(F) else 0.0
    return {"N": N, "k": k, "rangos_medios": R, "chi2": float(chi2), "p_chi2": float(p_chi2), "F": float(F), "p_F": p_F}


def diferencia_critica_nemenyi(k: int, N: int, alfa: float = 0.05) -> float:
    q = stats.studentized_range.ppf(1 - alfa, k, np.inf) / np.sqrt(2)
    return float(q * np.sqrt(k * (k + 1) / (6 * N)))


def wilcoxon_holm(X, nombres: list, alfa: float = 0.05) -> pd.DataFrame:
    """Wilcoxon de rangos con signo por pares y p ajustados por Holm; tambien el tamano del efecto."""
    X = np.asarray(X, dtype=float)
    filas = []
    for i, j in itertools.combinations(range(X.shape[1]), 2):
        d = X[:, i] - X[:, j]
        p = 1.0 if np.allclose(d, 0) else float(stats.wilcoxon(d, zero_method="wilcox").pvalue)
        filas.append({"a": nombres[i], "b": nombres[j], "p": p, "mediana_dif": float(np.median(d)),
                      "i": i, "j": j})
    df = pd.DataFrame(filas)
    df["p_holm"] = multipletests(df["p"], alpha=alfa, method="holm")[1]
    df["sig_holm"] = df["p_holm"] < alfa
    return df


def comparar_metodos(X, nombres: list, alfa: float = 0.05) -> dict:
    """Friedman, Nemenyi y Wilcoxon-Holm; un par es significativo solo si ambos procedimientos lo detectan."""
    fr = friedman_iman_davenport(X)
    cd = diferencia_critica_nemenyi(fr["k"], fr["N"], alfa)
    pares = wilcoxon_holm(X, nombres, alfa)
    R = fr["rangos_medios"]
    pares["dif_rangos"] = [abs(R[i] - R[j]) for i, j in zip(pares["i"], pares["j"])]
    pares["sig_nemenyi"] = pares["dif_rangos"] > cd
    pares["significativo"] = pares["sig_holm"] & pares["sig_nemenyi"]
    return {"friedman": fr, "cd": cd, "pares": pares.drop(columns=["i", "j"]),
            "rangos": pd.Series(R, index=nombres)}


def intervalo_wilson(exitos: int, n: int, z: float = 1.96) -> tuple:
    if n == 0:
        return (np.nan, np.nan)
    p = exitos / n
    centro = (p + z * z / (2 * n)) / (1 + z * z / n)
    medio = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (centro - medio, centro + medio)


def remuestreo_series(valores_por_serie: np.ndarray, replicas: int = 1000, semilla: int = 0) -> tuple:
    """Intervalo del 95 % de la media de un valor por serie, remuestreando series completas."""
    v = np.asarray(valores_por_serie, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return (np.nan, np.nan)
    r = np.random.default_rng(semilla)
    medias = [v[r.integers(0, len(v), len(v))].mean() for _ in range(replicas)]
    return (float(np.percentile(medias, 2.5)), float(np.percentile(medias, 97.5)))


def matriz_spearman(X) -> np.ndarray:
    """Correlacion de Spearman entre las filas de X (series, tiempo); NaN si alguna fila es constante."""
    X = np.asarray(X, dtype=float)
    R = np.apply_along_axis(stats.rankdata, 1, X)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.corrcoef(R)


def grupos_correlacionados(rho, umbral: float = 0.8) -> list:
    """Componentes conexas del grafo de pares con |rho| >= umbral; devuelve el grupo de cada serie."""
    rho = np.asarray(rho, dtype=float)
    n = len(rho)
    padre = list(range(n))

    def raiz(i):
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if np.isfinite(rho[i, j]) and abs(rho[i, j]) >= umbral:
                padre[raiz(j)] = raiz(i)
    return [raiz(i) for i in range(n)]
