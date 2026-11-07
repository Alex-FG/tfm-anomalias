# Desviaciones, decisiones de implementación y limitaciones observadas

Cambios posteriores a la congelación del protocolo (etiqueta `protocolo-v1`): ninguno. Las decisiones siguientes se tomaron antes de congelar y no figuran en el capítulo 4 de la v05, por lo que se declaran en el capítulo 5.

## Decisiones de implementación no fijadas en el capítulo 4

| Tema | Decisión |
|---|---|
| Etiquetas de las copias de validación | Ventana de detección de la anomalía inyectada, es decir, de t_ini a t_fin + w_eval, igual para todos los métodos |
| AUC-PR | Precisión media (`average_precision_score`); VUS-PR con la implementación de sus autores y margen máximo w_eval |
| Extended Isolation Forest | Submuestra de 256 |
| Isolation Forest | Submuestra {128, 256}; si hay menos ventanas se usan todas |
| Autoencoder | ReLU, Adam, pérdida MSE, lote de 256, parada temprana con el 10 % final del entrenamiento |
| Signo de las anomalías sintéticas | Aleatorio también en la degradación y en el cambio de nivel |
| Relleno de huecos | Causal: solo las 5 primeras muestras de cada hueco; sin efecto, porque ningún conjunto tiene valores faltantes |
| Selección de configuración | Media del AUC-PR por serie y después entre series; empates por menor índice |
| Revisión de la Tabla 8 | Retorno del pico 1,5 a 6; inicio de la degradación 0,3 a 0,1; Spearman 0,6 a 0,3 (kappa de 0,353 a 0,447) |
| Coste | Cinco series por conjunto elegidas con semilla fija, un lote de hasta 5000 ventanas de prueba y cinco repeticiones; memoria como pico residente muestreado cada 2 ms |

## Limitaciones observadas al ejecutar

- En A3 y A4, la fracción de muestras en alerta en la prueba es de 0,4 a 0,55 (presupuesto: 1/24), probablemente por la tendencia; las métricas por eventos están distorsionadas y se informa de ellas junto con las alertas por muestra.
- En NAB y A1 las muestras en alerta también superan el presupuesto (12 al 26 %).
- La línea base supera el presupuesto de falsas alertas por día en prueba (NAB 0,65; SMD 1,35).
- La memoria de los ajustes de menos de 10 ms no es fiable.
- La correlación de Spearman entre series no se puede calcular en Yahoo (la marca de tiempo es un contador sin calendario); se calcula en NAB (por fecha, sobre el tramo de entrenamiento compartido) y en SMD (media de las 38 métricas) con `scripts/12_correlacion_series.py` (D20).
- La selección de ventana tiende al máximo de la rejilla en NAB, A1, A3 y A4, posiblemente por las etiquetas de validación con margen w_eval.
- La clasificación manual la hizo un único evaluador.

## Desviaciones tras la congelación

| Fecha | Apartado del capítulo 4 | Qué cambió | Motivo | Efecto en los resultados |
|---|---|---|---|---|
