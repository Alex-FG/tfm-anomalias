# tfm-anomalias

Código del Trabajo Fin de Máster *Evaluación experimental de algoritmos de detección de anomalías no supervisados en métricas de infraestructura IT* (Máster Universitario en Inteligencia Artificial, UNIR). Autor: Alex Fabricio Farinango Granada.

El protocolo experimental está descrito en el capítulo 4 de la memoria y su parametrización, en `configs/protocolo.yaml`. Toda desviación se anota en `desviaciones.md`.

## Entorno

Python 3.11 con las versiones de `requirements.lock`. Todos los métodos se ejecutan en CPU.

```bash
conda create -n tfm python=3.11 -y
conda activate tfm
pip install -r requirements.lock
pip install isotree
pip install vus --no-deps
```

Si la instalación de `isotree` falla en Windows, hacen falta las Microsoft C++ Build Tools. Después, `pip install -e .` deja disponible el paquete `tfm`.

## Datos

Los datos no se distribuyen con el repositorio y no deben añadirse a él. Se descargan de sus fuentes originales y su ubicación local se indica en `configs/rutas.local.yaml` (no versionado; ejemplo en `configs/rutas.ejemplo.yaml`).

| Conjunto | Fuente |
|---|---|
| NAB | https://github.com/numenta/NAB |
| SMD | https://github.com/NetManAIOps/OmniAnomaly |
| Yahoo S5 | https://huggingface.co/datasets/YahooResearch/ydata-labeled-time-series-anomalies-v1_0 (términos de uso de Yahoo: investigación no comercial, atribución y sin redistribución) |

El commit exacto y la fecha de descarga de cada conjunto se registran en `configs/datos.yaml`.

## Estructura

```text
configs/    parámetros del protocolo, conjuntos y rutas
src/tfm/    código del proyecto
scripts/    un script por etapa
tests/      pruebas automáticas, entre ellas las de fuga de información
notebooks/  exploración y análisis
results/    resúmenes de resultados
reports/    tablas y figuras de la memoria
```

## Pruebas

```bash
pytest
```
