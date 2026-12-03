"""Pruebas de los scripts de la revision 2 con datos sinteticos en carpetas temporales (no son experimentos)."""
import importlib.util
import json
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

from tfm.config import RAIZ
from tfm.marco import METODOS


def cargar_script(nombre):
    spec = importlib.util.spec_from_file_location(nombre.replace(".py", "").replace("-", "_"), RAIZ / "scripts" / nombre)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- datos sinteticos con el formato de results/
def metricas_sinteticas(conjunto="NAB", n=24, semilla=0):
    r = np.random.default_rng(semilla)
    base = {m: 0.2 + 0.03 * i for i, m in enumerate(METODOS)}
    filas, eventos, sint = [], [], []
    for s in range(n):
        for m in METODOS:
            for sem in ([11, 22] if m in ("isolation_forest", "autoencoder") else [11]):
                filas.append({"conjunto": conjunto, "serie": f"s{s:02d}", "id": s, "metodo": m, "semilla": sem,
                              "vus_pr": base[m] + 0.05 * r.standard_normal(), "fa_dia": r.uniform(0.1, 1.0),
                              "alertas_muestra": r.uniform(0.01, 0.2), "min_por_muestra": 5.0})
                eventos.append({"conjunto": conjunto, "serie": f"s{s:02d}", "id": s, "metodo": m, "semilla": sem,
                                "evento": 0, "a_lb": float(r.integers(-3, 3)), "min_por_muestra": 5.0})
                for k, tipo in enumerate(["pico_abrupto", "degradacion_gradual", "fallo_sostenido"] * 2):
                    sint.append({"conjunto": conjunto, "serie": f"s{s:02d}", "metodo": m, "semilla": sem, "copia": k,
                                 "tipo": tipo, "detectada": bool(r.random() < 0.3 + 0.05 * METODOS.index(m)),
                                 "a_lb": float(r.integers(-2, 3)), "a_imp_4": float(r.integers(0, 20))})
    coste = [{"conjunto": conjunto, "serie": "s00", "metodo": m, "n_metricas": 1, "t_entrenamiento_s": 0.1 * (i + 1),
              "t_inferencia_ms_por_1000": 1.0 + i, "tamano_modelo_mb": 0.5, "memoria_entrenamiento_mb": 10.0,
              "memoria_inferencia_mb": 5.0} for i, m in enumerate(METODOS)]
    return pd.DataFrame(filas), pd.DataFrame(eventos), pd.DataFrame(sint), pd.DataFrame(coste)


def test_marco_revisado_extremo_a_extremo(tmp_path, monkeypatch):
    mod = cargar_script("16_marco_revisado.py")
    monkeypatch.setattr(mod, "CONJUNTOS", ["NAB"])
    ms, ev, sy, co = metricas_sinteticas()
    (tmp_path / "met").mkdir()
    ms.to_csv(tmp_path / "met" / "metricas_serie.csv", index=False)
    ev.to_csv(tmp_path / "met" / "eventos.csv", index=False)
    sy.to_csv(tmp_path / "sint.csv", index=False)
    co.to_csv(tmp_path / "coste.csv", index=False)
    monkeypatch.setattr(sys, "argv", ["x", "--metricas", str(tmp_path / "met"), "--coste", str(tmp_path / "coste.csv"),
                                      "--sinteticas", str(tmp_path / "sint.csv"), "--v1", str(tmp_path / "no_hay"),
                                      "--salida", str(tmp_path / "out"), "--replicas", "300"])
    mod.main()
    tab = pd.read_csv(tmp_path / "out" / "tabla.csv")
    assert len(tab) == 8                                     # 4 perfiles x 2 niveles de recursos
    assert not tab["recomendado_dominado"].any()             # el filtro de Pareto lo impide
    cj = pd.read_csv(tmp_path / "out" / "validacion_conjuntos.csv")
    assert set(cj.columns) >= {"perdida_marco", "perdida_unico", "valido"}
    ni = pd.read_csv(tmp_path / "out" / "no_inferioridad.csv")
    assert (ni["p_holm"].dropna() >= ni["p"].dropna() - 1e-12).all()


# ---------------------------------------------------------------- E3, E2, E5a, E4 y E5b con series sinteticas
from tfm.config import cargar_yaml  # noqa: E402
from tfm.experimento import Serie  # noqa: E402

CFG = cargar_yaml("protocolo.yaml")


def serie_sintetica(n=2400, semilla=0, ident=0):
    r = np.random.default_rng(semilla)
    t = np.arange(n)
    x = (np.sin(2 * np.pi * t / 48) + 0.15 * r.normal(size=n)).reshape(-1, 1)
    et = np.zeros(n, dtype=int)
    et[2000:2004] = 1                                          # una anomalia real en la prueba
    k1, k2 = int(n * 0.3), int(n * 0.5)
    return Serie(ident, "NAB", f"sint{ident}", x, et, (0, k1), (k1, k2), (k2, n), 64, 288,
                 [{"ini": 2000, "fin": 2003, "ref": 2000}])


def test_alertas_reproduce_las_falsas_alertas_del_protocolo(tmp_path):
    mod = cargar_script("17_alertas_agrupamiento.py")
    from tfm.metricas import evaluar_eventos
    s = serie_sintetica()
    a, b = s.te
    rng = np.random.default_rng(1)
    st = rng.random(b - a).astype(np.float32)
    r = {"conjunto": "NAB", "serie": s.nombre, "w_eval": 64, "m_d": 288, "metodos": {
        "knn|11": {"metodo": "knn", "semilla": 11, "tau": 0.995, "s_test": st}}}
    joblib.dump(r, tmp_path / "000.joblib")
    ev = mod.eventos_prueba(s)
    filas = mod.trabajar(tmp_path / "000.joblib", ev, [0, 0.5, 1, 2], 240.0)
    f1 = next(f for f in filas if f["factor"] == 1)
    prot = evaluar_eventos(st > 0.995, ev, 64, 288)
    assert f1["n_fa"] == prot["n_fa"]
    nfa = [f["n_fa"] for f in sorted(filas, key=lambda f: f["factor"])]
    assert nfa == sorted(nfa, reverse=True)                    # mas separacion, menos eventos


def test_seleccion_anidada(tmp_path, monkeypatch):
    mod = cargar_script("18_seleccion_anidada.py")
    rng = np.random.default_rng(0)
    (tmp_path / "seleccion" / "NAB").mkdir(parents=True)
    series = [f"s{i:02d}" for i in range(15)]
    for i, s in enumerate(series):
        filas = [{"metodo": m, "config": k, "params": {"k": k}, "ap": list(rng.random(3) + (0.3 if k == 1 else 0))}
                 for m in ("knn", "linea_base") for k in (0, 1)]
        (tmp_path / "seleccion" / "NAB" / f"{i:03d}.json").write_text(json.dumps({"serie": s, "filas": filas}))
    (tmp_path / "elegidas.json").write_text(json.dumps({"NAB": {"knn": {"config": 1}, "linea_base": {"config": 1}}}))
    pd.DataFrame({"conjunto": "NAB", "serie": series}).to_csv(tmp_path / "ms.csv", index=False)
    monkeypatch.setattr(sys, "argv", ["x", "--entrada", str(tmp_path), "--elegidas", str(tmp_path / "elegidas.json"),
                                      "--metricas", str(tmp_path / "ms.csv"), "--salida", str(tmp_path / "out"),
                                      "--conjuntos", "NAB"])
    mod.main()
    r = pd.read_csv(tmp_path / "out" / "resumen.csv")
    assert r.loc[0, "elecciones"] == 5 and r.loc[0, "distintas"] == 0


def test_sinteticas_frente_a_reales(tmp_path):
    mod = cargar_script("22_sinteticas_frente_a_reales.py")
    for nombre in ("smd.csv", "yahoo_A1.csv"):
        pd.DataFrame({"longitud": [1, 2, 40, 100], "D": [5.0, 12.0, 3.0, 6.0],
                      "tipo": ["pico_abrupto", "pico_abrupto", "no_clasificable", "degradacion_gradual"]}).to_csv(
            tmp_path / nombre, index=False)
    re_ = mod.reales(tmp_path, con_global=False)
    t = re_[(re_["conjunto"] == "SMD") & (re_["tipo"] == "todos")].iloc[0]
    assert t["frac_D_4_a_8"] == pytest.approx(0.5) and t["frac_L_hasta_3"] == pytest.approx(0.5)
    (tmp_path / "prueba" / "NAB").mkdir(parents=True)
    (tmp_path / "prueba" / "SMD").mkdir(parents=True)
    sp = {"tipo": "degradacion_gradual", "subtipo": None, "longitud": 90, "rampa": 60, "amplitud": 6.0,
          "sigma_loc": [0.5]}
    sc = np.zeros(154, dtype=np.float32)
    sc[30:] = 1.0                                               # primera alerta a mitad de la rampa
    joblib.dump({"specs": [sp], "metodos": {"knn|11": {"metodo": "knn", "semilla": 11, "tau": 0.5, "s_copias": [sc]}}},
                tmp_path / "prueba" / "NAB" / "000.joblib")
    iy, ra = mod.inyectadas_y_rampa(tmp_path)
    fila = ra[ra["conjunto"] == "NAB"].iloc[0]
    assert fila["frac_detectadas_en_rampa"] == 1.0 and fila["nivel_sigma_mediana"] == pytest.approx(6.0 * 31 / 60)


def test_hiperparametros_validacion_y_prueba_con_una_serie(tmp_path, monkeypatch):
    mod = cargar_script("19_revision_hiperparametros.py")
    monkeypatch.setattr(mod, "METODOS", ["knn", "pca"])
    monkeypatch.setattr(mod, "series_de", lambda c, rutas, cfg, datos: iter([serie_sintetica()]))
    rev = cargar_yaml("revision_2.yaml")["hiperparametros"]
    eleg = {"NAB": {"knn": {"params": {"k": 5, "w": 64}}, "pca": {"params": {"varianza_retenida": 0.5, "w": 64}}}}
    mod.parte_validacion("NAB", CFG, {}, {}, rev, eleg, tmp_path, 1)
    mod.parte_prueba("NAB", CFG, {}, {}, rev, eleg, tmp_path, 1)
    v = json.loads((tmp_path / "validacion" / "NAB" / "000.json").read_text())
    assert {f["origen"] for f in v["filas"]} >= {"ventana", "extension:k", "extension:varianza_retenida"}
    assert sum(f["elegida"] for f in v["filas"]) == 2
    p = json.loads((tmp_path / "prueba" / "NAB" / "000.json").read_text())
    assert len(p["filas"]) == 6 and all(np.isfinite(f["auc_pr"]) for f in p["filas"])


def test_sensibilidad_sinteticas_con_una_serie(tmp_path, monkeypatch):
    mod = cargar_script("20_sensibilidad_sinteticas.py")
    monkeypatch.setattr(mod, "METODOS", ["linea_base", "knn"])
    monkeypatch.setattr(mod, "series_de", lambda c, rutas, cfg, datos: iter([serie_sintetica()]))
    rev = cargar_yaml("revision_2.yaml")["sinteticas"]
    eleg = {"NAB": {"knn": {"params": {"k": 5, "w": 64}}}}
    mod.ejecutar("NAB", CFG, {}, {}, rev, eleg, tmp_path, 1)
    r = json.loads((tmp_path / "NAB" / "000.json").read_text())
    td = r["metodos"]["knn"]["t_det"]
    assert set(td) == {"control", "amplitud_mitad", "amplitud_doble", "duracion_mitad"}
    n = len(r["specs"])
    det = {k: sum(t is not None for t in v) for k, v in td.items()}
    assert all(len(v) == n for v in td.values())
    assert det["amplitud_doble"] >= det["control"] >= det["amplitud_mitad"]


# ---------------------------------------------------------------- E9
def test_deteccion_de_fondo_extremo_a_extremo(tmp_path, monkeypatch):
    mod = cargar_script("25_deteccion_de_fondo.py")
    (tmp_path / "prueba" / "NAB").mkdir(parents=True)
    for k in range(12):
        st = np.zeros(300, dtype=np.float32)
        st[20:25] = 1.0                                        # alerta de fondo en la ventana de la primera copia
        sp = lambda t0: {"tipo": "degradacion_gradual", "subtipo": None, "t_ini": t0, "t_fin": t0 + 9,
                         "t_imp": {"3": t0 + 4, "4": t0 + 6, "5": t0 + 8}}
        specs = [sp(1010), sp(1100), sp(1200)]                 # la prueba empieza en la posicion 1000
        con = np.zeros(20, dtype=np.float32)
        con[2] = 1.0                                           # detectada 4 muestras antes del impacto
        sin = np.zeros(20, dtype=np.float32)
        fondo = np.zeros(20, dtype=np.float32)
        fondo[10:15] = 1.0
        joblib.dump({"serie": f"s{k:02d}", "te": (1000, 1300), "specs": specs, "metodos": {
            "knn|11": {"metodo": "knn", "semilla": 11, "tau": 0.5, "s_test": st, "s_copias": [fondo, con, sin]}}},
            tmp_path / "prueba" / "NAB" / f"{k:03d}.joblib")
    monkeypatch.setattr(sys, "argv", ["x", "--brutos", str(tmp_path), "--resumen", str(tmp_path / "no_hay.csv"),
                                      "--salida", str(tmp_path / "out"), "--conjuntos", "NAB"])
    mod.main()
    f = pd.read_csv(tmp_path / "out" / "deteccion_fondo.csv").iloc[0]
    assert f["tasa"] == pytest.approx(2 / 3) and f["fondo"] == pytest.approx(1 / 3)
    assert f["exceso"] == pytest.approx(1 / 3) and f["fraccion_detecciones_con_fondo"] == pytest.approx(0.5)
    assert f["n_limpias"] == 24 and f["tasa_limpias"] == pytest.approx(0.5)
    a = pd.read_csv(tmp_path / "out" / "anticipacion_limpias.csv").iloc[0]
    assert a["a_imp_mediana_limpias"] == pytest.approx(20.0) and a["antes_del_impacto_limpias"] == 1.0
    s = pd.read_csv(tmp_path / "out" / "por_serie.csv")
    assert len(s) == 12 and (s["exceso"] - (s["tasa"] - s["fondo"])).abs().max() < 1e-12


def test_marco_con_el_exceso_sobre_el_fondo(tmp_path, monkeypatch):
    mod = cargar_script("16_marco_revisado.py")
    monkeypatch.setattr(mod, "CONJUNTOS", ["NAB"])
    ms, ev, sy, co = metricas_sinteticas()
    (tmp_path / "met").mkdir()
    ms.to_csv(tmp_path / "met" / "metricas_serie.csv", index=False)
    ev.to_csv(tmp_path / "met" / "eventos.csv", index=False)
    sy.to_csv(tmp_path / "sint.csv", index=False)
    co.to_csv(tmp_path / "coste.csv", index=False)
    r = np.random.default_rng(3)
    # exceso inventado: solo la linea base supera claramente al fondo
    ex = [{"conjunto": "NAB", "tipo": t, "metodo": m, "serie": s,
           "exceso": (0.5 if m == "linea_base" else 0.0) + 0.02 * r.standard_normal()}
          for t in ("pico_abrupto", "degradacion_gradual", "fallo_sostenido") for m in METODOS
          for s in sorted(ms["serie"].unique())]
    pd.DataFrame(ex).to_csv(tmp_path / "ex.csv", index=False)
    monkeypatch.setattr(sys, "argv", ["x", "--metricas", str(tmp_path / "met"), "--coste", str(tmp_path / "coste.csv"),
                                      "--sinteticas", str(tmp_path / "sint.csv"), "--v1", str(tmp_path / "no_hay"),
                                      "--exceso", str(tmp_path / "ex.csv"), "--salida", str(tmp_path / "out"),
                                      "--replicas", "300"])
    mod.main()
    tab = pd.read_csv(tmp_path / "out" / "tabla.csv")
    assert (tab[tab["tipo"] != "general"]["recomendado"] == "linea_base").all()
    assert tab[(tab["tipo"] == "general")]["mejor"].iloc[0] != "linea_base"
