# Semana 11, Sesión 2: Esquemas de validación y evaluación de modelos

> Objetivo de la sesión: seleccionar un esquema de validación adecuado al contexto de los datos de tu proyecto (aleatorio, temporal, por grupo) y elegir la métrica de evaluación correcta según el costo relativo de cada tipo de error.

**Lectura previa de esta sesión:** ["How Metrics (and LLMs) Can Trick You: A Field Guide to Paradoxes"](https://singularityfeed.com/how-metrics-and-llms-can-trick-you-a-field-guide-to-paradoxes/), copia en Singularity Feed.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Chip Huyen, capítulo 6 (desarrollo y evaluación de modelos offline).

## Requisitos antes de esta sesión

**Solución.** Instalar [las dependencias](./desarrollo/requirements.txt) con Python 3.12. Abrir [validación](./desarrollo/ejercicio1_validacion.ipynb) y [fraude y umbral](./desarrollo/ejercicio2_fraude_y_umbral.ipynb) desde `desarrollo/`.

Nada nuevo que instalar: todo lo de hoy está en scikit-learn. Ten a mano tu `pipeline_proyecto.py` y el modelo final que elegiste la sesión pasada. Los laboratorios de hoy son notebooks, como los de la Semana 10 y la sesión pasada.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es la paradoja de la exactitud (accuracy paradox)? ¿Qué métricas recomienda en su lugar?**

Un modelo puede lograr una exactitud alta al predecir casi siempre la clase mayoritaria y omitir los casos que nos interesa detectar. Para clasificación desbalanceada, el artículo sugiere precisión, recall y F1. En el apartado sobre LLM, también menciona PR-AUC. [Copia de la lectura](https://singularityfeed.com/how-metrics-and-llms-can-trick-you-a-field-guide-to-paradoxes/)

**El artículo cita la ley de Goodhart: "cuando una medida se convierte en objetivo, deja de ser una buena medida". ¿Qué ejemplo da, y qué tiene que ver con elegir un modelo por una sola métrica?**

En el ejemplo, un medio ficticio se propone alargar un 20 % las sesiones. El equipo añade introducciones más largas y relleno. Aumenta el tiempo de reproducción y baja la calidad del contenido. En fraude, premiar solo la exactitud puede favorecer una regla que marca todo como legítimo y omite todos los fraudes. [Copia de la lectura](https://singularityfeed.com/how-metrics-and-llms-can-trick-you-a-field-guide-to-paradoxes/)

## Pregunta de apertura

La sesión pasada elegiste el modelo con menor error sobre los 595 viajes de prueba. ¿Cuánto cambiaría ese error si la división hubiera sido otra? ¿Lo viste en algún lado del registro?

La corrida guardó la semilla y un MAE para esos 595 viajes. Con otra división cambiarían los viajes de entrenamiento y de prueba. Para estimar cuánto, hacen falta varias divisiones y los resultados de cada una.

## Ejercicio 1: tres formas de validar el mismo modelo

Notebook: [`starter/ejercicio1_validacion.ipynb`](./starter/ejercicio1_validacion.ipynb), sobre [`starter/viajes_features.csv`](./starter/viajes_features.csv), con la preparación de [`starter/preparacion_taxis.py`](./starter/preparacion_taxis.py). Ya trae una función `evaluar` que corre una validación cruzada con el esquema que le pases y guarda el error de cada pliegue. Los 4 `TODO` son tres esquemas de validación y dos métricas. Córrelo completo una vez antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1):** con una sola división, el gradient boosting dio 1.2754 y el bosque 1.3016. Con 5 pliegues al azar, ¿esperas que los cinco errores del gradient boosting sean parecidos entre sí? ¿Cuánto esperas que varíen?

Esperaba variaciones de unos pocos centavos porque cada pliegue contiene casi 600 viajes de las mismas semanas. El MAE del ensamblaje quedó entre 1.16 y 1.28 USD, con una desviación de 0.0361 USD.

**Respuesta 2 (TODO 2):** en la validación temporal, cada pliegue entrena con los viajes anteriores y valida con los siguientes. ¿Esperas un error mayor o menor que con pliegues al azar? ¿Por qué?

Esperaba un MAE mayor en orden temporal. Los primeros pliegues tienen menos datos de entrenamiento y todos evalúan viajes posteriores. El promedio subió de 1.2288 a 1.3099 USD.

**Respuesta 3 (TODO 3):** en la validación por zona, ninguna zona de origen aparece a la vez en entrenamiento y en validación. ¿Qué pliegue crees que va a tener el peor error?

Esperaba que el peor pliegue incluyera el aeropuerto. Si se deja fuera JFK como origen, el entrenamiento pierde muchos ejemplos de tarifa fija. El pliegue 5, con JFK y Brooklyn, llegó a 6.43 USD de MAE.

**Respuesta 4 (TODO 4):** la app muestra una tarifa estimada antes del viaje, y el pasajero reclama si la real sale más de 20% por encima. ¿Qué métrica dice mejor cuántos reclamos va a haber: el MAE, el RMSE, o el porcentaje de viajes subestimados en más de 20%?

El 4.37 % de los viajes tuvo una tarifa real mayor que 1.2 veces la estimada. Esa proporción coincide con la condición del reclamo. El MAE fue 1.2754 USD y el RMSE 1.9213 USD. Ambos resumen tamaños de error, sin contar cuántos cruzan el 20 %.

**Lo que confirmó la tabla, esquema por esquema:**

| Esquema y modelo | MAE promedio (USD) | Desv. entre pliegues (USD) | Peor pliegue (USD) |
|---|---:|---:|---:|
| Aleatorio, gradient boosting | 1.2288 | 0.0361 | 1.28 |
| Aleatorio, bosque | 1.2880 | 0.0291 | 1.34 |
| Temporal, gradient boosting | 1.3099 | 0.0693 | 1.40 |
| Por zona, gradient boosting | 2.2996 | 2.0648 | 6.43 |

## Durante los ConcepTests

**ConcepTest 1. Tu voto, antes de discutir en pareja** (A, B, C o D):

NO SE REALIZO LA ACTIVIDAD EN CLASE

**Tu razonamiento:**

NO SE REALIZO LA ACTIVIDAD EN CLASE

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

NO SE REALIZO LA ACTIVIDAD EN CLASE

**ConcepTest 2. Tu voto, antes de discutir en pareja** (A, B, C o D):

NO SE REALIZO LA ACTIVIDAD EN CLASE

**Tu razonamiento:**

NO SE REALIZO LA ACTIVIDAD EN CLASE

## Ejercicio 2: el 95% que no detecta nada

Solo o en pareja. Notebook: [`starter/ejercicio2_fraude_y_umbral.ipynb`](./starter/ejercicio2_fraude_y_umbral.ipynb), sobre [`starter/pagos_taxi.csv`](./starter/pagos_taxi.csv): 6000 pagos de la app de taxis, de los que unos 300 resultaron fraudulentos. Mismo esqueleto del Ejercicio 1, con un problema de clasificación. Los pasos 1 a 3 tienen `TODO`; los pasos 4 y 5 solo tienen la comprobación. Complétalos hasta que todas digan `OK`.

**Respuesta 1:** ¿qué accuracy tiene la línea base que nunca predice fraude? ¿Y qué recall?

La línea base acertó el 95.08 % de los pagos y su recall fue cero. Marcó todos como legítimos y dejó pasar los 295 fraudes.

**Respuesta 2:** ¿cuánto mejora la accuracy del gradient boosting sobre la línea base, y cuánto mejora el recall? ¿Cuál de los dos números describe mejor lo que gana la empresa?

El gradient boosting pasó de 95.08 % a 97.12 % de exactitud, una mejora de 2.04 puntos. El recall pasó de 0 % a 46.10 %. El recall describe mejor la ganancia para la empresa porque mide qué fracción de los fraudes detectó.

**Respuesta 3:** con el umbral 0.5, ¿cuántos fraudes deja pasar el gradient boosting? ¿Qué umbral eligió el paso 5, y cuántos fraudes y falsas alarmas tiene con ese umbral?

Con 0.50 dejó pasar 159 fraudes y generó 14 falsas alarmas. El costo mínimo se obtuvo con 0.10: detectó 173 fraudes, dejó pasar 122 y generó 222 falsas alarmas, con un costo total de 5 546 USD.

**Si terminas antes:** si la revisión manual de una falsa alarma costara 20 dólares en vez de 3, ¿el umbral elegido sube o baja? Cambia la constante y comprueba.

Al subir la revisión a 20 USD, el umbral de menor costo pasó de 0.10 a 0.50. Con ese costo, las falsas alarmas adicionales de los umbrales bajos pesan más.

## Ejercicio 3: la validación y la métrica de tu proyecto

[Archivos del Ejercicio 3](desarrollo/ejercicio3/README.md)


La solución está en el [notebook de validación](desarrollo/ejercicio3/validacion_proyecto.ipynb). Instala las [dependencias del proyecto](../semana-12-sesion-01/desarrollo/ejercicio3/requirements.txt). La tabla de [pliegues](desarrollo/ejercicio3/pliegues.csv) registra los cuatro resultados por modelo y por esquema. El umbral se selecciona con predicciones temporales fuera de muestra antes de medir en la [prueba final](desarrollo/ejercicio3/prueba_final.csv).


Usa tu `pipeline_proyecto.py` y el modelo final de la sesión pasada. Esta vez no hay plantilla.

### Entregable 1: `validacion_proyecto.ipynb`

Un notebook, al lado de tu `pipeline_proyecto.py`, que evalúe tu modelo final (y el segundo mejor) con validación cruzada, con dos esquemas: el que corresponde a tus datos (temporal si predices el futuro, por grupo si la misma entidad aparece muchas veces, estratificado si clasificas una clase poco frecuente) y uno al azar, para comparar. El notebook guarda una tabla con el promedio, la desviación y cada pliegue.

### Entregable 2: la métrica del negocio

Escribe qué error es más caro en tu proyecto (sobreestimar o subestimar, un falso positivo o un falso negativo) y cuánto, aunque sea aproximado. Calcula en el mismo notebook una métrica que refleje ese costo, además de la métrica que venías usando.

### Entregable 3: respuestas

**¿Qué esquema de validación corresponde a tu proyecto, y por qué?**

Usamos cuatro ventanas temporales de hasta dos años, con entrenamiento anterior y una separación de 430 días. La última termina con el bloque disponible para desarrollo. Esa espera evita usar etiquetas que aún no se habrían conocido. El esquema aleatorio estratificado es una comparación, porque mezcla fechas y puede incluir valoraciones de un jugador en ambos lados.

**¿Cambió la conclusión entre el esquema al azar y el tuyo? Muestra los números.**

El orden se mantuvo. La validación aleatoria dio 0,7037 para el ensamblaje y 0,7000 para la red. En orden temporal bajaron a 0,6880 y 0,6678. La mezcla de períodos y el mayor volumen de entrenamiento por pliegue aleatorio forman parte de esa diferencia.

**¿La diferencia entre tu modelo final y el segundo es mayor que la variación entre pliegues? ¿Sigues eligiendo el mismo?**

La ventaja temporal media fue 0,0202. La desviación entre pliegues fue 0,0058 para el ensamblaje y 0,0281 para la red. Mantengo el ensamblaje, que ganó en los cuatro pliegues temporales. La diferencia por pliegue va de 0,0042 a 0,0581 y la mayor ventaja ocurre en el primer período. Conviene volver a evaluar con ventanas futuras y comparar también por jugador.

**¿Qué métrica del negocio elegiste, y qué dice que no decía la anterior?**

Asignamos **1 unidad por revisión innecesaria y 3 por depreciación omitida**. La alerta prioriza una revisión humana. El 3 a 1 expresa cuántas revisiones adicionales aceptaríamos para detectar otra depreciación. Es un supuesto operativo del laboratorio. Transfermarkt distingue sus valoraciones de los precios pagados y la FIFA registra traspasos realizados. Ninguna de esas cifras mide el costo de perder una alerta. El uso de datos y video para orientar la revisión tiene respaldo en el estudio de contratación de Frost, Groom y Nicholls. [Definición de Transfermarkt](https://www.transfermarkt.us/navigation/mwdefinition) · [Metodología de FIFA](https://inside.fifa.com/transfer-system/transfer-reports/methodology) · [Frost, Groom y Nicholls](https://journals.sagepub.com/doi/10.1177/17479541251315948)

El indicador es `1000 × (3 × FN + FP) / n`. En prueba, el ensamblaje con umbral 0,70 dio 337,1 unidades por mil frente a 416,7 sin alertas y 342,5 para la red con su umbral 0,65. Omitió 7 643 de 12 502 depreciaciones y generó 7 415 falsas alarmas. Con umbral 0,50 omitió 4 043 y generó 21 678 falsas alarmas, con costo de 375,6. El 0,70 reduce la carga en este escenario a costa de detectar menos casos.

Con costos de omisión de 1, 2, 3 y 5 unidades, los umbrales temporales del ensamblaje fueron 0,90, 0,80, 0,70 y 0,55. El rango muestra cuánto cambia la decisión según el costo supuesto. El entrenamiento pondera las clases, así que 0,70 funciona como corte empírico de la puntuación. Antes de interpretarlo como probabilidad de depreciación, comprobaría la calibración con una cohorte reciente. En un piloto mediría el esfuerzo por revisión y cuántos casos omitidos habría podido atender el equipo. [Tabla de sensibilidad](desarrollo/ejercicio3/umbrales.csv) · [Método de evaluación con costos relativos de Vickers y Elkin](https://journals.sagepub.com/doi/10.1177/0272989X06295361)

## Antes de la próxima sesión

**Lectura:** ["MLOps: Batch vs Online ML Systems"](https://medium.com/mlops-republic/mlops-batch-vs-online-ml-system-cbacee834837), MLOps Republic. [Lectura alternativa sobre inferencia por lotes y en línea](https://cloud.google.com/discover/what-is-batch-inference), Google Cloud.

La app de taxis usa dos modelos: uno estima la tarifa antes de pedir el viaje, otro decide si un pago es fraude. ¿Alguno de los dos se podría calcular una vez por noche para todos los casos posibles? ¿Cuál tiene que responder en el momento, y en cuánto tiempo?

Los viajes ya reservados se pueden puntuar durante la noche. Un viaje solicitado en el momento necesita su tarifa antes de que el usuario acepte. El fraude también necesita respuesta en línea si se quiere actuar antes de cobrar. Daría al servicio un presupuesto de decenas de milisegundos para que quepa en el flujo de pago.

## Nota sobre el proyecto de laboratorio

Por el avance asíncrono de los laboratorios y del proyecto definitivo, este ejercicio usa la versión simplificada iniciada en 08-02.
