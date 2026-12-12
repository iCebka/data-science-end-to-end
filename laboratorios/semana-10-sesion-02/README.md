# Semana 10, Sesión 2: Entrenamiento y comparación de modelos II: ¿ensamblaje, red neuronal simple o un LLM?

> Objetivo de la sesión: comparar, sobre el problema de tu proyecto, un modelo de ensamblaje, una red neuronal simple entrenada con una librería de alto nivel y un LLM usado vía prompting, y decidir cuál conviene según desempeño, costo y explicabilidad.

**Lectura previa de esta sesión:** ["Machine Learning vs LLM: Differences, Applications & Impact"](https://www.neuralconcept.com/post/ml-vs-llm-key-differences-applications-engineering-impact), Neural Concept.

**Referencia de esta sesión:** [Neural network models, supervised (documentación oficial de scikit-learn)](https://scikit-learn.org/stable/modules/neural_networks_supervised.html).

## Requisitos antes de esta sesión

**Solución.** Instalar [las dependencias](./desarrollo/requirements.txt) con Python 3.12. Abrir [red neuronal](./desarrollo/ejercicio1_red_neuronal.ipynb) y [tres soluciones](./desarrollo/ejercicio2_tres_soluciones.ipynb) desde `desarrollo/`. Esta última usa la respuesta del LLM ya incluida en `respuestas_llm.txt`. Para regenerar el prompt en un contenedor, usar `docker compose run --build --rm ejercicio2` desde `desarrollo/`. El archivo queda en `output/ejercicio2/prompt_llm.txt`.

- Nada nuevo que instalar: la red neuronal es `MLPRegressor`, de scikit-learn.
- Acceso a un LLM de chat (ChatGPT, Claude, Gemini u otro; la versión gratuita alcanza), para el Ejercicio 2.
- La tabla de resultados de tu proyecto de la sesión pasada, y tu `pipeline_proyecto.py`.

Como la sesión pasada, los laboratorios son notebooks que importan la preparación de un script (`preparacion_taxis.py` en los Ejercicios 1 y 2, tu `pipeline_proyecto.py` en el 3).

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿para qué tipo de datos y de problema conviene el aprendizaje automático clásico, y para cuál un LLM?**

El aprendizaje automático clásico conviene cuando tenemos datos estructurados y buscamos resolver problemas específicos, como clasificación, regresión o predicción de valores. Los LLM son más adecuados para trabajar con lenguaje natural, especialmente cuando necesitamos interpretar, resumir o generar texto.

**El artículo compara las dos opciones en datos, costo y explicabilidad. ¿Cuál de esas tres diferencias pesa más para tu proyecto?**

Para nuestro proyecto considero que pesa más la explicabilidad. Queremos estimar el riesgo de depreciación de los jugadores, y estas predicciones podrían influir en decisiones económicas importantes para un club. Por eso, además de obtener una buena predicción, necesitamos poder identificar qué variables influyeron en ella y ofrecer información que ayude a justificar las decisiones.

## Pregunta de apertura

**Para estimar la tarifa de un viaje, podrías entrenar un ensamblaje, entrenar una red neuronal o escribirle a un LLM los datos del viaje y pedirle un número. ¿Qué tendrías que medir de cada opción, además del error, para decidir cuál usar en la app de taxis?**

Además del error, mediría el tiempo de entrenamiento y de respuesta, el costo computacional de cada opción y su capacidad para explicar las predicciones. También consideraría la consistencia de los resultados, ya que una misma entrada debería producir la misma tarifa, y la facilidad de integrar y mantener cada modelo dentro de la aplicación.

## Ejercicio 1: una red neuronal frente al ensamblaje

Notebook: [`starter/ejercicio1_red_neuronal.ipynb`](./starter/ejercicio1_red_neuronal.ipynb), sobre [`starter/viajes_features.csv`](./starter/viajes_features.csv). Ya entrena el gradient boosting de la sesión pasada con la misma preparación y la misma división, importadas de [`starter/preparacion_taxis.py`](./starter/preparacion_taxis.py). Los 3 `TODO` son la red neuronal, cuántos parámetros aprendió y qué columnas usa más el ensamblaje. Córrelo completo una vez antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1):** sin resolver, la red sale peor que el ensamblaje y aparece una advertencia `ConvergenceWarning`. ¿Qué crees que significa? ¿Qué esperas al dejarla entrenar hasta 1000 iteraciones?

La advertencia ConvergenceWarning indica que la red neuronal alcanzó el límite de iteraciones sin cumplir el criterio de convergencia. Al aumentar el límite a 1000 iteraciones, esperaría que pueda ajustar mejor sus parámetros y reducir el error, aunque esto no garantiza que supere al ensamblaje y seguramente aumentará el tiempo de entrenamiento.

**Respuesta 2 (TODO 2):** una capa oculta de 64 neuronas recibe las 25 columnas preparadas y entrega una tarifa. ¿Cuántos números tiene que aprender?

La red tiene que aprender los pesos de las 25 entradas hacia las 64 neuronas, los 64 sesgos de la capa oculta, los 64 pesos hacia la salida y un sesgo final.

$$(25 \times 64) + 64 + 64 + 1 = 1729$$

**Respuesta 3 (TODO 3):** ¿qué columna esperas que el ensamblaje use más? Si la app le muestra al conductor por qué la tarifa estimada es 70 dólares, ¿cuál de los dos modelos te permite responder?

Esperaría que la distancia del viaje sea la variable más importante, porque normalmente explica buena parte de la tarifa. Entre los dos modelos, el ensamblaje permitiría justificar mejor la estimación, ya que podemos consultar la importancia de sus variables. Sin embargo, para explicar por qué un viaje específico cuesta 70 dólares necesitaríamos analizar esa predicción individual, no solamente las importancias generales.

**Lo que confirmó la salida, TODO por TODO:**

```
s10e1  | gradient boosting    entrenamiento  1.0705   prueba  1.2754     0.16 s
s10e1  | red neuronal         entrenamiento  1.0882   prueba  1.1695     1.39 s
s10e1  | 
s10e1  |            modelo  mae_entrenamiento  mae_prueba  segundos
s10e1  | gradient boosting             1.0705      1.2750     0.164
s10e1  |      red neuronal             1.0882      1.1695     1.394
s10e1  | 
s10e1  | Parametros de la red: 1729
s10e1  | Las 3 columnas mas importantes para el ensamblaje:
s10e1  | numericas__distancia_km      0.9824
s10e1  | ya_listas__es_tarifa_fija    0.0120
s10e1  | ya_listas__es_hora_pico      0.0028

```

La red neuronal consiguió un menor error de prueba que el ensamblaje, aunque necesitó más tiempo de entrenamiento. También se confirmó que la distancia es, por mucho, la variable más importante para el ensamblaje, con una importancia de 0.9824.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

NO SE REALIZO LA ACTIVIDAD EN CLASE

**Tu razonamiento:**

NO SE REALIZO LA ACTIVIDAD EN CLASE

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

NO SE REALIZO LA ACTIVIDAD EN CLASE

## Ejercicio 2: tres soluciones sobre los mismos 20 viajes

Solo o en pareja. Notebook: [`starter/ejercicio2_tres_soluciones.ipynb`](./starter/ejercicio2_tres_soluciones.ipynb), sobre el mismo `viajes_features.csv`. Los pasos 1 a 3 tienen `TODO`; los pasos 4 y 5 solo tienen la comprobación.

1. Completa los `TODO` 1 a 3 y corre las celdas hasta la que escribe `prompt_llm.txt`: 30 viajes con su tarifa como ejemplos y 20 viajes sin tarifa.
2. Copia `prompt_llm.txt` completo en un LLM de chat. Guarda los 20 números que responda, uno por línea, en `respuestas_llm.txt`, en la carpeta `starter`.
3. Completa los pasos 4 y 5 y corre sus celdas y la de la comprobación hasta que todas digan `OK`. Los modelos ya están entrenados en el kernel: no hace falta volver a correr las celdas de arriba. Para el paso 5, busca el precio por millón de tokens de entrada del modelo que usaste en la página de precios de su proveedor.

**Respuesta 1:** ¿qué LLM usaste? Completa la tabla con los números de tu corrida.

Se guardaron tres respuestas de ChatGPT al mismo prompt, sin anotar la versión exacta del modelo. El notebook evalúa las tres y la tabla usa la primera. Los 0.7255 USD salen de 2 902 caracteres, 500 consultas y un supuesto de 2 USD por millón de tokens de entrada. El cálculo excluye los tokens de salida.

| | Error en los 20 viajes | Costo de entrenar | Costo de 10 000 viajes al mes | ¿Puedes explicar una predicción? |
|---|---|---|---|---|
| Gradient boosting | 0.8957 USD | 0.15 s en la corrida de referencia | Inferencia local, sin tarifa por consulta | Se pueden inspeccionar las variables que más pesan. Para un viaje concreto hace falta un análisis adicional. |
| Red neuronal | 0.9637 USD | 1.35 s en la corrida de referencia | Inferencia local, sin tarifa por consulta | Sus pesos no dan una regla directa para un viaje concreto. |
| LLM | 3.8515 USD | Se usó un modelo ya entrenado | 0.7255 USD en tokens de entrada | El prompt devuelve solo números. Los tres intentos dieron estimaciones distintas. |

**Respuesta 2:** corre el mismo prompt otra vez, en una conversación nueva. ¿Te dio los mismos 20 números? ¿Qué problema le trae eso a una app que le cobra al pasajero?

No, las tres ejecuciones dieron resultados diferentes. El MAE del LLM pasó de 3.8515 en la primera a 1.0125 en la segunda y 3.7175 en la tercera. Incluso hubo un viaje para el que estimó $7.02 en una ejecución y $70 en las otras dos.

Esto sería un problema para una aplicación de taxis, porque un mismo viaje podría recibir tarifas muy diferentes sin que cambien sus características. Necesitamos que las estimaciones sean consistentes para evitar cobros arbitrarios.

**Respuesta 3:** busca en tus 20 respuestas la peor predicción del LLM. ¿Qué tiene de particular ese viaje? ¿Lo habría aprendido el ensamblaje con las 2380 filas de entrenamiento?

La peor predicción de los intentos 1 y 3 ocurrió en el viaje 13 de la muestra. Su tarifa real era de $11.46, pero el LLM estimó $70 en dos ejecuciones, produciendo un error absoluto de $58.54. En la segunda ejecución estimó $7.02, mucho más cerca del valor real.

El viaje fue de JFK a JFK, 1.01 km, con un pasajero y pago en efectivo. La tarifa fija de 70 USD se aplica entre JFK y Manhattan. El ensamblaje recibe esa distinción como feature y tuvo un MAE de 0.8957 USD en la muestra.

**Si terminas antes:** el error en los 20 viajes de muestra no es el mismo que en los 595 de prueba. ¿Por qué no se mide el LLM sobre los 595, y qué tan confiable es una comparación sobre 20?

El LLM no se evaluó sobre los 595 viajes porque habría que proporcionarle muchas más entradas, posiblemente en varios prompts, aumentando el costo y el trabajo necesario. En cambio, los modelos tradicionales pueden procesar todo el conjunto de prueba directamente.

Una comparación sobre apenas 20 viajes es poco confiable, porque unos pocos casos pueden alterar considerablemente el promedio. De hecho, observamos que una sola predicción del LLM cambió mucho el MAE entre ejecuciones. Para obtener conclusiones más sólidas necesitaríamos evaluar una muestra mayor y repetir las pruebas.

## Ejercicio 3: ¿qué solución conviene para tu proyecto?

[Archivos del Ejercicio 3](desarrollo/ejercicio3/README.md)


### Entregable 1: `comparar_proyecto.ipynb`

El [notebook](desarrollo/comparar_proyecto.ipynb) usa el [script de comparación](desarrollo/ejercicio3_comparar_proyecto.py) y el pipeline compartido. Instala las [dependencias del proyecto](../semana-12-sesion-01/desarrollo/ejercicio3/requirements.txt) y arranca desde `desarrollo/`. La red tiene 5 377 parámetros. El CSV registra los segundos de cada entrenamiento.

### Entregable 2: la prueba del LLM

La muestra tiene cinco depreciaciones y cinco casos negativos del conjunto de prueba. Se conserva el [prompt original](desarrollo/output/ejercicio3/prompt_llm.txt) y se vuelven a puntuar sus [diez respuestas guardadas](desarrollo/output/ejercicio3/respuestas_llm.txt). El script verifica que las filas y su orden coincidan con el prompt guardado.

### Entregable 3: la decisión

| Opción | Balanced accuracy en 10 casos | Balanced accuracy en toda la prueba | Costo y explicabilidad |
|---|---:|---:|---|
| Gradient boosting | 0,7000 | 0,6985 | Corre localmente. Se puede estudiar la importancia de sus entradas. |
| Red neuronal | 0,6000 | 0,6848 | Corre localmente. Sus pesos no dan una explicación directa del caso. |
| LLM | 0,7000 | — | La versión y el precio exacto de la consulta no quedaron registrados. Respondió con etiquetas. |

Usaría el ensamblaje para continuar. Ganó en las 90 018 valoraciones de la comparación temporal. Los diez casos del LLM son un diagnóstico balanceado, distinto de la prevalencia real, y un acierto adicional mueve 0,10 su balanced accuracy. [CSV reproducido](desarrollo/output/ejercicio3/resultados_comparacion.csv) · [Predicciones de la muestra](desarrollo/output/ejercicio3/predicciones_10.csv)

## Antes de la próxima sesión

**Lectura:** ["Version Controlling in Practice: Data, ML Model, and Code"](https://medium.com/data-science/version-controlling-in-practice-data-ml-model-and-code-e13c518067dc), Towards Data Science.

Dos compañeros reportan errores distintos para "el mismo" gradient boosting sobre los mismos datos de taxis. ¿Qué tendrías que saber de cada corrida para descubrir por qué no coinciden?

Para descubrir por qué obtuvieron errores diferentes, necesitaríamos conocer la versión del dataset, las transformaciones aplicadas, cómo dividieron los datos en entrenamiento y prueba y qué semilla aleatoria utilizaron.

También revisaríamos la versión del código, los hiperparámetros del Gradient Boosting, las versiones de las librerías y la métrica utilizada para evaluar el error.

Con esta información podríamos reproducir ambas ejecuciones y determinar qué diferencias explican los resultados. Por eso es importante llevar un control de versiones no solo del código, sino también de los datos, la configuración y los modelos entrenados.

## Nota sobre el proyecto de laboratorio

Por el avance asíncrono de los laboratorios y del proyecto definitivo, este ejercicio usa la versión simplificada iniciada en 08-02.
