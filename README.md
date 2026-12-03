# tfm-anomalias

Código del Trabajo Fin de Máster *Evaluación experimental de algoritmos de detección de anomalías no supervisados en métricas de infraestructura IT* (Máster Universitario en Inteligencia Artificial, UNIR). Autor: Alex Fabricio Farinango Granada.

El protocolo experimental está descrito en el capítulo 4 de la memoria y su parametrización, en `configs/protocolo.yaml`. La regla de decisión final y las comprobaciones añadidas están en `configs/revision_2.yaml`. Toda desviación se anota en `desviaciones.md`.

## Versiones del procedimiento

| Versión | Commit o etiqueta | Qué contiene |
|---|---|---|
| Protocolo congelado | etiqueta `protocolo-v1` (2026-11-07) | Configuración y código antes de tocar el tramo de prueba; sumas SHA-256 en `results/manifiestos/protocolo_v1.json` |
| Selección de hiperparámetros | etiqueta `v1-seleccion` | `results/seleccion/` (ejecutada con el código de `protocolo-v1`) |
| Ejecución en prueba | etiqueta `v1-seleccion` | Cada archivo de `resultados_brutos/prueba` guarda el commit con el que se generó |
| Métricas, estadística y coste | etiqueta `v1-resultados` | `results/metricas/`, `results/resumen/`, `results/coste/` |
| Correlación entre series | etiqueta `v1-correlacion` | `results/correlacion/` |
| Primera versión de la regla de decisión | etiqueta `v1-marco` | `results/marco/` |
| Regla de decisión final y comprobaciones añadidas | etiqueta `revision-2` | `results/revision2/` y `results/manifiestos/revision_2.json` |

Los resultados del capítulo 5 proceden del protocolo congelado. El capítulo 6 aplica la regla de decisión final (`scripts/16_marco_revisado.py`), que se corrigió después de conocer los resultados de la primera versión (`scripts/14_marco_seleccion.py`). La primera se conserva para compararlas (apartado 6.4 y Anexo C). Las comprobaciones añadidas se declaran en el apartado 4.9 y en `desviaciones.md`.

En la copia pública se retiraron del historial los archivos con posiciones de anomalías de Yahoo S5 (`results/clasificacion/yahoo_A1.csv` y `results/clasificacion/inicial/yahoo_A1.csv`) y se vaciaron las columnas de posición de las filas de Yahoo en `results/metricas/eventos.csv`, porque sus términos de uso impiden redistribuirlos. Los pasos 3 y 8 los generan de nuevo. Por eso los identificadores de los commits difieren de los que guardan los manifiestos, y `EQUIVALENCIA_COMMITS.csv` relaciona unos con otros.

Las sumas SHA-256 de los manifiestos se calcularon en Windows. En dos archivos del manifiesto `protocolo_v1.json` la suma corresponde a finales de línea CRLF.

## Entorno

Python 3.11 con las versiones de `requirements.lock`. Todos los métodos se ejecutan en CPU y el coste se mide con un único hilo.

```bash
conda create -n tfm python=3.11 -y
conda activate tfm
pip install -r requirements.lock
pip install isotree==0.6.1.post10
pip install vus==0.0.6 --no-deps
pip install -e .
```

Si la instalación de `isotree` falla en Windows, hacen falta las Microsoft C++ Build Tools. Equipo usado: AMD Ryzen 7 9800X3D, 32 GB de RAM, Windows 11.

## Datos

Los datos no se distribuyen con el repositorio y no deben añadirse a él. Se descargan de sus fuentes originales y su ubicación local se indica en `configs/rutas.local.yaml` (no versionado; ejemplo en `configs/rutas.ejemplo.yaml`). La carpeta `resultados_brutos` (puntuaciones de cada serie) tampoco se versiona.

| Conjunto | Fuente |
|---|---|
| NAB | https://github.com/numenta/NAB |
| SMD | https://github.com/NetManAIOps/OmniAnomaly |
| Yahoo S5 | https://huggingface.co/datasets/YahooResearch/ydata-labeled-time-series-anomalies-v1_0 (términos de uso de Yahoo: investigación no comercial, atribución y sin redistribución) |

El commit exacto y la fecha de descarga de cada conjunto se registran en `configs/datos.yaml`, y sus sumas SHA-256 en `results/manifiestos/`.

## Semillas

| Uso | Semilla | Dónde |
|---|---|---|
| Generación de anomalías sintéticas en prueba | 20260101 | `protocolo.yaml`, `semillas.generacion_anomalias` |
| Copias de validación de la selección | 20260101 + 1 000 000 | `ejecucion.seleccion_serie` |
| Modelo en la selección | 1 | `ejecucion.seleccion_serie` |
| Repeticiones en prueba (IF, EIF y autoencoder) | 11, 22, 33, 44, 55 | `protocolo.yaml`, `semillas.repeticiones` |
| Muestra de la revisión manual | 20260107 | `protocolo.yaml`, `clasificacion_real.semilla_muestra` |
| Series de la medición de coste | 20260101 + 7 | `scripts/11_coste.py` |
| Particiones de la validación cruzada del marco | 20260101 | `scripts/14_marco_seleccion.py` y `scripts/16_marco_revisado.py` |
| Remuestreo de la regla revisada | 20261123 | `revision_2.yaml`, `regla_revisada.semilla_remuestreo` |

## Reproducción

Cada script se ejecuta desde la raíz del repositorio con el entorno `tfm` activado. Los tiempos son los medidos en el equipo del autor. Los marcados con (*) necesitan el equipo libre: conviene cerrar máquinas virtuales y servidores de modelos.

| Paso | Comando | Salida | Tiempo |
|---|---|---|---|
| 1 | `python scripts/02_descargar_datos.py` | datos y manifiestos | minutos |
| 2 | `python scripts/03_exploracion_datos.py` | `results/exploracion/` (Tabla 13) | segundos |
| 3 | `python scripts/04_clasificar_reales.py` y `python scripts/05_kappa.py` | `results/clasificacion/` (Tablas 16 y 17) | minutos, más la revisión manual |
| 4 | `python scripts/06_piloto.py` | `results/piloto/` | minutos |
| 5 | `python scripts/congelar_protocolo.py` y etiqueta `protocolo-v1` | `results/manifiestos/protocolo_v1.json` | segundos |
| 6 (*) | `python scripts/lanzar.py seleccion` y `python scripts/07b_agregar_seleccion.py` | `results/seleccion/` (Tabla 15) | unas 3 h |
| 7 (*) | `python scripts/lanzar.py prueba` | `resultados_brutos/prueba` | unos 60 min |
| 8 | `python scripts/09_calcular_metricas.py` | `results/metricas/` | minutos |
| 9 | `python scripts/10_resumen_estadistico.py` | `results/resumen/` (Tablas 18 a 20, 22 a 24 y 35 a 39) | minutos |
| 10 (*) | `python scripts/11_coste.py` | `results/coste/` (Tabla 26) | ~20 min (estimado) |
| 11 | `python scripts/12_correlacion_series.py` | `results/correlacion/` | segundos |
| 12 | `python scripts/13_figuras_capitulo5.py` | `reports/figuras/` (Figuras 3 y 4) | segundos |
| 13 | `python scripts/14_marco_seleccion.py` | `results/marco/`, primera versión de la regla (Tablas 47 a 49) | segundos |

### Regla de decisión final y comprobaciones añadidas

Leen los resultados anteriores y escriben en `results/revision2/`. Ninguno cambia los resultados del protocolo.

| Id | Comando | Qué responde | Tiempo |
|---|---|---|---|
| E1 | `python scripts/16_marco_revisado.py` | Regla con no inferioridad, filtro de Pareto y tiempo en falsa alerta (Tablas 27 a 30) | < 5 min |
| E2 | `python scripts/18_seleccion_anidada.py` | Selección de hiperparámetros dentro de cada partición del marco (apartado 6.2) | < 5 min |
| E3 | `python scripts/17_alertas_agrupamiento.py` | Agrupamiento de alertas y duración de las falsas alertas (Tablas 21, 40 y 41) | 10-20 min |
| E4 (*) | `python scripts/lanzar_revision2.py hiperparametros` y `python scripts/19_revision_hiperparametros.py --parte resumen` | Preferencia por la ventana máxima y bordes de la rejilla (apartado 5.2) | 70-90 min |
| E5a | `python scripts/22_sinteticas_frente_a_reales.py` | Amplitudes y duraciones sintéticas frente a reales (Tabla 46) | minutos |
| E5b (*) | `python scripts/lanzar_revision2.py sinteticas` y `python scripts/20_sensibilidad_sinteticas.py --parte resumen` | Sensibilidad a la amplitud y la duración inyectadas (apartado 5.7) | unos 60 min |
| E6 (*) | `python scripts/11_coste.py --conjuntos SMD --series 28 --salida results/revision2/coste/SMD`, `python scripts/11_coste.py --conjuntos NAB,A1,A3,A4 --series 20 --salida results/revision2/coste/univariantes` y `python scripts/21_variabilidad_coste.py` | Variabilidad del coste entre series (apartado 5.8) | unas 2 h, sin otras ejecuciones a la vez |
| E8 | `python scripts/23_deriva_validacion_prueba.py` | Deriva entre validación y prueba (Tabla 42) | minutos |
| E9 | `python scripts/25_deteccion_de_fondo.py` | Detecciones que coinciden con alertas de fondo (Tablas 25 y 43 a 45) | minutos |
| E9b | `python scripts/16_marco_revisado.py --exceso results/revision2/fondo/por_serie.csv --salida results/revision2/marco_exceso` | Regla con el exceso de detección en los perfiles por tipo (apartado 6.3) | < 5 min |
| Figura 5 | `python scripts/15_figura_capitulo6.py --tabla results/revision2/marco/tabla.csv --salida reports/figuras/fig_pareto_regla_definitiva.png` | Frente de Pareto con la regla final | segundos |
| Cierre | `python scripts/24_manifiesto_revision2.py` y etiqueta `revision-2` | `results/manifiestos/revision_2.json` | segundos |

Después de E6, `python scripts/16_marco_revisado.py --coste results/revision2/coste/coste.csv --salida results/revision2/marco_coste_ampliado` repite la regla revisada con el coste ampliado.

## Estructura

```text
configs/    parámetros del protocolo, de la revisión 2, de los conjuntos y rutas
src/tfm/    código del proyecto (revision2.py: funciones de los análisis posteriores)
scripts/    un script por etapa
tests/      pruebas automáticas, entre ellas las de fuga de información
notebooks/  exploración y análisis
results/    resúmenes de resultados (los brutos quedan fuera de Git)
reports/    tablas y figuras de la memoria
evidencias/ capturas de los hitos (entorno, repositorio, etiqueta del protocolo)
```

## Pruebas

```bash
pytest
```

Las pruebas usan datos sintéticos y no necesitan los conjuntos reales.
