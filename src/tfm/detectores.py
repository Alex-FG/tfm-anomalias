"""Detectores con interfaz comun: ajustar(W) y puntuar(W); mayor puntuacion = mas anomalo.

Los siete metodos reciben ventanas aplanadas (n, w*d). La linea base recibe la serie
(n, d), porque evalua cada instante y cada metrica por separado. Todos usan un unico
hilo de CPU. Nunca se usan etiquetas: el ajuste solo ve ventanas de entrenamiento.
"""
import numpy as np


def submuestreo_uniforme(W, max_n: int):
    """Limita el conjunto de referencia con un submuestreo temporal uniforme."""
    if len(W) <= max_n:
        return W
    return W[np.linspace(0, len(W) - 1, max_n).astype(int)]


class IsolationForestDet:
    nombre, usa_ventanas = "isolation_forest", True

    def __init__(self, n_estimators, max_samples, semilla=0):
        self.n_estimators, self.max_samples, self.semilla = n_estimators, max_samples, semilla

    def ajustar(self, W):
        from sklearn.ensemble import IsolationForest
        # si hay menos ventanas que la submuestra, se usan todas (apartado 4.3)
        self.m_ = IsolationForest(n_estimators=self.n_estimators,
                                  max_samples=min(self.max_samples, len(W)),
                                  random_state=self.semilla, n_jobs=1).fit(W)
        return self

    def puntuar(self, W):
        return -self.m_.score_samples(W)


class ExtendedIsolationForestDet:
    nombre, usa_ventanas = "extended_isolation_forest", True

    def __init__(self, ndim, ntrees, sample_size=256, semilla=0):
        self.ndim, self.ntrees, self.sample_size, self.semilla = ndim, ntrees, sample_size, semilla

    def ajustar(self, W):
        from isotree import IsolationForest
        self.m_ = IsolationForest(sample_size=min(self.sample_size, len(W)), ntrees=self.ntrees,
                                  ndim=self.ndim, nthreads=1, random_seed=self.semilla).fit(W)
        return self

    def puntuar(self, W):
        return self.m_.predict(W)


class KNNDet:
    nombre, usa_ventanas = "knn", True

    def __init__(self, k, max_referencia=20000):
        self.k, self.max_referencia = k, max_referencia

    def ajustar(self, W):
        from pyod.models.knn import KNN
        ref = submuestreo_uniforme(W, self.max_referencia)
        self.m_ = KNN(n_neighbors=self.k, method="largest", n_jobs=1).fit(ref)   # distancia al k-esimo vecino
        return self

    def puntuar(self, W):
        return self.m_.decision_function(W)


class LOFDet:
    """LOF en modo novelty: las ventanas nuevas se puntuan sin incorporarse al conjunto."""
    nombre, usa_ventanas = "lof", True

    def __init__(self, k, max_referencia=20000):
        self.k, self.max_referencia = k, max_referencia

    def ajustar(self, W):
        from sklearn.neighbors import LocalOutlierFactor
        ref = submuestreo_uniforme(W, self.max_referencia)
        self.m_ = LocalOutlierFactor(n_neighbors=self.k, novelty=True, n_jobs=1).fit(ref)
        return self

    def puntuar(self, W):
        return -self.m_.score_samples(W)


class OCSVMDet:
    nombre, usa_ventanas = "ocsvm", True

    def __init__(self, nu, gamma, max_entrenamiento=10000):
        self.nu, self.gamma, self.max_entrenamiento = nu, gamma, max_entrenamiento

    def ajustar(self, W):
        from sklearn.svm import OneClassSVM
        ref = submuestreo_uniforme(W, self.max_entrenamiento)
        var = ref.var()
        g0 = 1.0 / (ref.shape[1] * var) if var > 0 else 1.0 / ref.shape[1]   # gamma0 = 1 / (m Var(X))
        # gamma0_por_10 solo lo usa la comprobacion de bordes de la revision 2 (scripts/19); no cambia el protocolo-v1
        g = g0 / 10 if self.gamma == "gamma0_div_10" else (g0 * 10 if self.gamma == "gamma0_por_10" else g0)
        self.m_ = OneClassSVM(kernel="rbf", nu=self.nu, gamma=g).fit(ref)
        return self

    def puntuar(self, W):
        return -self.m_.decision_function(W)


class PCADet:
    nombre, usa_ventanas = "pca", True

    def __init__(self, varianza_retenida):
        self.varianza_retenida = varianza_retenida

    def ajustar(self, W):
        from sklearn.decomposition import PCA
        self.m_ = PCA(n_components=self.varianza_retenida, svd_solver="full").fit(W)
        return self

    def puntuar(self, W):
        R = self.m_.inverse_transform(self.m_.transform(W))
        return ((W - R) ** 2).sum(axis=1)       # error de reconstruccion


class AutoencoderDet:
    """Autoencoder denso m -> 64 -> dim_latente -> 64 -> m; parada temprana en el 10 % final."""
    nombre, usa_ventanas = "autoencoder", True

    def __init__(self, dim_latente, tasa_aprendizaje, paciencia=10, max_epocas=100,
                 fraccion_parada=0.10, batch=256, semilla=0):
        self.dim_latente, self.tasa, self.paciencia = dim_latente, tasa_aprendizaje, paciencia
        self.max_epocas, self.fraccion_parada, self.batch, self.semilla = max_epocas, fraccion_parada, batch, semilla

    def ajustar(self, W):
        import keras
        from keras import layers
        keras.utils.set_random_seed(self.semilla)
        k = int(len(W) * (1 - self.fraccion_parada))
        ent, val = (W[:k], W[k:]) if 0 < k < len(W) else (W, W)
        m = W.shape[1]
        self.m_ = keras.Sequential([
            keras.Input(shape=(m,)),
            layers.Dense(64, activation="relu"),
            layers.Dense(self.dim_latente, activation="relu"),
            layers.Dense(64, activation="relu"),
            layers.Dense(m),
        ])
        self.m_.compile(optimizer=keras.optimizers.Adam(self.tasa), loss="mse")
        parada = keras.callbacks.EarlyStopping(monitor="val_loss", patience=self.paciencia,
                                               restore_best_weights=True)
        self.m_.fit(ent, ent, validation_data=(val, val), epochs=self.max_epocas,
                    batch_size=self.batch, shuffle=True, verbose=0, callbacks=[parada])
        return self

    def puntuar(self, W):
        # llamada directa por bloques: evita el reentrenamiento del grafo (retracing) de predict con formas distintas
        R = np.vstack([self.m_(W[i:i + 4096], training=False).numpy() for i in range(0, len(W), 4096)])
        return ((W - R) ** 2).mean(axis=1)


class LineaBase:
    """Umbral estatico robusto: max_j |x_j - mediana_j| / (1,4826 * MAD_j) (apartado 4.3).

    Si MAD = 0 la escala es 1,2533 * desviacion absoluta media; si tambien es nula, 1.
    Recibe la serie (n, d), no ventanas.
    """
    nombre, usa_ventanas = "linea_base", False

    def ajustar(self, X):
        X = np.asarray(X, dtype=float).reshape(len(X), -1)
        self.mediana_ = np.median(X, axis=0)
        mad = np.median(np.abs(X - self.mediana_), axis=0)
        dam = np.mean(np.abs(X - X.mean(axis=0)), axis=0) * 1.2533
        self.escala_ = np.where(mad > 0, 1.4826 * mad, np.where(dam > 0, dam, 1.0))
        self.n_con_respaldo_ = int(((mad == 0) & (dam > 0)).sum())
        self.n_constantes_ = int(((mad == 0) & (dam == 0)).sum())
        return self

    def puntuar(self, X):
        X = np.asarray(X, dtype=float).reshape(len(X), -1)
        return (np.abs(X - self.mediana_) / self.escala_).max(axis=1)


def crear(metodo: str, params: dict, cfg: dict, semilla: int = 0):
    """Construye un detector a partir de una configuracion de la rejilla (sin la clave w)."""
    h = cfg["hiperparametros"]
    lim = h["limites"]
    p = {k: v for k, v in params.items() if k != "w"}
    if metodo == "isolation_forest":
        return IsolationForestDet(p["n_estimators"], p["max_samples"], semilla)
    if metodo == "extended_isolation_forest":
        return ExtendedIsolationForestDet(p["ndim"], p["ntrees"], h[metodo]["sample_size"], semilla)
    if metodo == "knn":
        return KNNDet(p["k"], lim["max_ventanas_referencia_knn_lof"])
    if metodo == "lof":
        return LOFDet(p["k"], lim["max_ventanas_referencia_knn_lof"])
    if metodo == "ocsvm":
        return OCSVMDet(p["nu"], p["gamma"], lim["max_ventanas_ocsvm"])
    if metodo == "pca":
        return PCADet(p["varianza_retenida"])
    if metodo == "autoencoder":
        a = h["autoencoder"]
        return AutoencoderDet(p["dim_latente"], p["tasa_aprendizaje"], a["paciencia"], a["max_epocas"],
                              a["fraccion_parada_temprana"], a["batch"], semilla)
    if metodo == "linea_base":
        return LineaBase()
    raise ValueError(f"metodo desconocido: {metodo}")
