# Desviaciones, decisiones de implementación y limitaciones observadas

Cambios posteriores a la congelación del protocolo (etiqueta `protocolo-v1`): ninguno en la ejecución principal. Tras la revisión del director de la segunda entrega (recibida el 2026-11-23) se añaden análisis posteriores, que no sustituyen a los resultados del protocolo y se registran en la última tabla. Las decisiones siguientes se tomaron antes de congelar y no figuran en el capítulo 4 de la v05, por lo que se declaran en el capítulo 5.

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

## Decisiones de implementación del marco de selección (fijadas antes de ejecutar `scripts/14_marco_seleccion.py`)

| Tema | Decisión |
|---|---|
| Perfiles por conjunto | Detección general en los cinco conjuntos; perfiles por tipo solo en NAB y SMD, los únicos con inyección por tipo. Cada uno, con y sin restricción de recursos |
| Mejor método del perfil | Mayor media entre series de la métrica principal |
| Significación | Apartado 4.6 con los ocho métodos: Friedman y, si rechaza, un par es significativo solo con Nemenyi y Wilcoxon-Holm; con diez series o menos no hay inferencia |
| Anticipación | Mediana por serie y después mediana entre series; la de la línea base respecto a sí misma es 0; en degradaciones, anticipación al impacto con 4 σ_loc |
| Coste | Mediana entre las series medidas; tiempos y tamaño divididos por el número de métricas del modelo; memoria por proceso, máximo de entrenamiento e inferencia |
| Oráculo | Mejor método factible del perfil en cada serie |
| Mejor método individual | Mayor media, entre los perfiles del conjunto, de la métrica principal en las series de construcción, entre los métodos factibles |
| Validación cruzada | Cinco particiones de las series de cada conjunto, con semilla 20260101; pérdida media por perfil y media entre perfiles |

## Limitaciones observadas al ejecutar

- El marco de selección no cumple los criterios de validación del apartado 4.7 en ningún conjunto (`results/marco/validacion_conjuntos.csv`). La regla no se ajustó tras ver el resultado. La pérdida del mejor método de cada perfil sin desempate es una referencia exploratoria posterior al protocolo.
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
| 2026-11-23 | 4.7, paso 2 | Regla revisada (E1, `scripts/16_marco_revisado.py`): la equivalencia con el mejor se demuestra con una prueba de no inferioridad con margen 0,05 (remuestreo pareado de series, 10 000 réplicas, Holm) en lugar de "diferencia no significativa o menor que 0,05" (D21) | El director señala que la falta de significación no demuestra equivalencia; la regla recomendaba métodos con detección muy inferior | Se presenta junto a la regla del protocolo, que sigue siendo el resultado preregistrado. Sus recomendaciones y su validación se calculan con las mismas series, por lo que son un análisis posterior |
| 2026-11-23 | 4.7, paso 3 | Filtro de Pareto (detección media frente a inferencia) antes del desempate y fracción de muestras en falsa alerta en lugar de falsas alertas por día (D23) | El 4.7 ya pedía que ningún método dominado fuera recomendado y falló en 17 de 22 perfiles; contar eventos oculta su duración | Igual que la fila anterior |
| 2026-11-23 | 4.3 y 4.7 | Selección de hiperparámetros repetida dentro de cada partición de la validación cruzada (E2, `scripts/18_seleccion_anidada.py`), solo con validación | Aclarar si la validación del marco vale para series nuevas | Informa de cuántas elecciones cambian; no modifica la configuración usada |
| 2026-11-23 | 4.5 | Sensibilidad del agrupamiento de alertas (0, w_eval/2, w_eval y 2 w_eval), duración de las falsas alertas y notificaciones con reenvío cada 4 h (E3, `scripts/17_alertas_agrupamiento.py`) | Justificar la duración del agrupamiento | Medidas adicionales; con w_eval reproduce las falsas alertas del protocolo |
| 2026-11-23 | 4.3 | Comprobación de la selección (E4, `scripts/19_revision_hiperparametros.py`): AUC-PR de validación con y sin margen posterior, un paso fuera de cada borde de la rejilla y diagnóstico en prueba por longitud de ventana con la semilla 11. Para el paso de γ se añade la opción `gamma0_por_10` en `detectores.py`, sin efecto en las configuraciones del protocolo | El director pide comprobar si la ventana máxima es una ventaja real o un efecto del procedimiento | El diagnóstico en prueba no cambia ninguna elección; la configuración elegida reproduce el AUC-PR de la selección |
| 2026-11-23 | 4.4 | Comparación de amplitudes y duraciones con las anomalías reales (E5a) y sensibilidad de la detección a la amplitud (×0,5 y ×2) y a la duración (×0,5) sobre las mismas anomalías (E5b) | Justificar la representatividad de las anomalías sintéticas | Análisis de sensibilidad; la condición de control reproduce la ejecución original con la semilla 11 |
| 2026-11-23 | 4.5 | Coste en las 28 series de SMD y las 19 de NAB y 20 de cada conjunto de Yahoo (E6) | Justificar la representatividad de las cinco series | Variabilidad entre series y estado frente a los límites con las medianas ampliadas |
| 2026-11-23 | 5.5 | Deriva entre validación y prueba y su correlación con las muestras en falsa alerta (E8) | Contrastar con datos una explicación que el capítulo 5 dejaba sin comprobar | Análisis descriptivo |
| 2026-12-02 | 4.5 | Alertas de fondo, exceso de detección y anticipación en ventanas sin alerta previa (E9, `scripts/25_deteccion_de_fondo.py`) | Una anomalía inyectada cuenta como detectada si hay alguna alerta en su ventana, y un método que pasa mucho tiempo en alerta puede acertar por coincidencia | Análisis adicional; la tasa reproduce la de `results/resumen` |
| 2026-12-02 | 4.7 | Regla final repetida con el exceso de detección en los perfiles por tipo (E9b) | Medir cuánto dependen las recomendaciones de las alertas de fondo | Análisis de sensibilidad del apartado 6.3 |
| 2026-12-02 | 4.7 | La regla con no inferioridad (E1) pasa a ser la regla de decisión del trabajo, según la indicación del director; la primera versión se conserva en el apartado 6.4 y el Anexo C | La primera versión recomendaba métodos con detección muy inferior y no cumplía los criterios de validación | Sustituye a lo indicado en las filas de 2026-11-23 sobre el paso 2 y el paso 3. La regla se corrigió después de conocer los resultados y se evalúa con las mismas series |
| 2026-12-03 | 4.5 | Las puntuaciones de la ejecución principal se guardaron en float32 y se compararon con un umbral en float64; en dos series la puntuación de varias copias es igual al umbral y el redondeo las cuenta como detectadas | Detectado por la comprobación de reproducibilidad de E5b (42 de 22 560 copias) y de E4 (VUS-PR de prueba de One-Class SVM, hasta 0,014) | No se repite la ejecución principal; los resultados del capítulo 5 conservan sus valores y el efecto se declara en el apartado 5.7. No cambia el método de mayor tasa ni las recomendaciones |
| 2026-12-03 | 4.3 | La comprobación E4 muestra que el margen posterior de las etiquetas de validación lleva la selección a la ventana máxima | Sin margen, la ventana mínima obtiene el mayor AUC-PR en 26 de 28 casos univariantes | Limitación declarada en los apartados 5.2, 5.10, 6.8 y 7; no se repite la selección |
