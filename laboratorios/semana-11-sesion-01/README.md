# Semana 11, Sesión 1: Gestión y trazabilidad de experimentos: eligiendo el modelo ganador con evidencia

> Objetivo de la sesión: registrar de forma trazable los parámetros, métricas y artefactos de las corridas de entrenamiento de las dos sesiones anteriores, y elegir el modelo final de tu proyecto con esa evidencia.

**Lectura previa de esta sesión:** ["Version Controlling in Practice: Data, ML Model, and Code"](https://medium.com/data-science/version-controlling-in-practice-data-ml-model-and-code-e13c518067dc), Towards Data Science.

**Referencia de esta sesión:** [ML Experiment Tracking (documentación oficial de MLflow)](https://mlflow.org/docs/latest/ml/tracking/).

## Requisitos antes de esta sesión

**Solución.** Instalar [las dependencias](./desarrollo/requirements.txt) con Python 3.12. Abrir [registro de corridas](./desarrollo/ejercicio1_registrar_corridas.ipynb) y [comparación](./desarrollo/ejercicio2_comparar_y_elegir.ipynb) desde `desarrollo/`. Para una ejecución independiente, iniciar Jupyter con `MLFLOW_TRACKING_URI=sqlite:///registro_taxis.db` desde esa carpeta.

Hoy se agrega una herramienta: MLflow, que registra cada corrida de entrenamiento. Como en un equipo de datos, el registro vive en un servidor de seguimiento (tracking server), no en tu notebook: el Codespace levanta uno en el puerto 5050 cada vez que inicia, y los notebooks lo encuentran por la variable de entorno `MLFLOW_TRACKING_URI`.

Si tu Codespace se creó antes de esta sesión, sincroniza tu fork y reconstruye el contenedor (`Ctrl+Shift+P` o `Cmd+Shift+P` → "Codespaces: Rebuild Container"; en tu laptop, "Dev Containers: Rebuild Container"). Reconstruir instala MLflow y configura el servidor; tus archivos no se pierden. Al terminar, comprueba desde una terminal:

```
bash .devcontainer/verificar.sh
```

Las últimas líneas deben decir `mlflow, version 2.17.2` y `servidor de MLflow: responde en http://127.0.0.1:5050`. Si el servidor no responde (por ejemplo, después de detener y volver a abrir el Codespace sin que arranque), levántalo a mano con `bash .devcontainer/mlflow-server.sh`.

La interfaz de MLflow se abre desde la pestaña **Ports** de VS Code: el puerto 5050, "MLflow (Semana 11)", con el ícono del globo. Ahí ves cada experimento, sus corridas, y puedes compararlas lado a lado.

Los laboratorios de hoy son notebooks, como los de la Semana 10, y la preparación se importa de `preparacion_taxis.py`. El registro (la base de datos del servidor y los modelos guardados) queda en la carpeta `.mlflow/` de la raíz del repositorio, que no se sube (está en `.gitignore`): lo que entregas es el notebook y la tabla de corridas que exporta.

**Si trabajas en tu laptop sin el contenedor (Opción B del README):** instala con `pip install -r requirements.txt` y, en una terminal aparte desde la raíz de tu fork, levanta el mismo servidor con `mlflow server --backend-store-uri sqlite:///.mlflow/mlflow.db --artifacts-destination .mlflow/artefactos --port 5050`. Antes de abrir los notebooks, define la variable `MLFLOW_TRACKING_URI=http://127.0.0.1:5050`. Sin esa variable, MLflow guarda el registro en una carpeta `mlruns` al lado de cada notebook, sin servidor: los notebooks también funcionan, pero cada carpeta tiene su propio registro.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué tres cosas hay que versionar en un proyecto de machine learning, y con qué herramienta versiona el autor cada una?**

En un proyecto de machine learning debemos versionar el código, los datos y los modelos. El autor utiliza Git para controlar los cambios en el código, DVC para gestionar las versiones de los datasets y MLflow para registrar los modelos entrenados junto con sus parámetros y métricas.

**¿Por qué no alcanza con Git para versionar los datos?**

Porque los datasets pueden ser muy grandes y cambiar con frecuencia. Git guarda las versiones dentro del historial del repositorio, por lo que mantener múltiples versiones de archivos grandes puede volverlo demasiado pesado. Herramientas como DVC permiten gestionar esas versiones sin almacenar todos los datos directamente en Git.

## Pregunta de apertura

Dos compañeros reportan errores distintos para "el mismo" gradient boosting sobre los mismos datos de taxis. ¿Qué tendrías que saber de cada corrida para descubrir por qué no coinciden?

Necesitaría conocer los hiperparámetros de cada modelo, la semilla utilizada para dividir los datos y cómo se realizó la preparación de las variables. También comprobaría que ambos utilizaron exactamente la misma versión del dataset y calcularon el error con la misma métrica. Con esa información podríamos identificar qué cambió entre las corridas y si los resultados son realmente comparables.

## Ejercicio 1: registrar cada corrida con MLflow

Notebook: [`starter/ejercicio1_registrar_corridas.ipynb`](./starter/ejercicio1_registrar_corridas.ipynb), sobre [`starter/viajes_features.csv`](./starter/viajes_features.csv), con la preparación de [`starter/preparacion_taxis.py`](./starter/preparacion_taxis.py). Entrena el bosque y el gradient boosting de la Semana 10, y después la corrida de un compañero. Los 4 `TODO` son el registro. Córrelo completo una vez antes de tocar nada (**Run All**).

**Respuesta 1 (antes de los TODO):** sin resolver, el notebook entrena los tres modelos e imprime sus errores. ¿Cuál de los dos gradient boosting tiene razón? ¿Qué parte de la salida te permite saberlo, y qué parte no?

Ambos resultados son válidos para sus respectivas divisiones de datos. El primer gradient boosting obtuvo un MAE de prueba de 1.2754 con la semilla 42, mientras que el del compañero obtuvo 1.1867 con la semilla 7. La salida permite ver que utilizaron semillas diferentes, pero no permite comprobar todavía que los hiperparámetros y la versión del dataset sean los mismos. Por eso, no podemos concluir que uno de los dos modelos sea mejor.

**Respuesta 2 (TODO 2 y 3):** de todo lo que se puede registrar de una corrida, ¿qué crees que explica la diferencia entre los dos gradient boosting? ¿Qué parámetro esperas ver distinto en la tabla del paso 5?

La diferencia parece estar en la división de los datos, porque los dos gradient boosting utilizan el mismo algoritmo, pero fueron evaluados sobre muestras distintas. Espero encontrar una diferencia en `semilla_division`: 42 para el primero y 7 para el compañero. La huella de los datos debería coincidir, ya que ambos utilizan el mismo archivo.

**Respuesta 3 (TODO 4):** el registro ya tiene los parámetros y las métricas. ¿Para qué guardar además el modelo entrenado?

Para poder recuperar el pipeline entrenado y utilizarlo nuevamente sin repetir el entrenamiento. Los parámetros y las métricas nos permiten conocer cómo se ejecutó la corrida y qué resultados obtuvo, pero no contienen los valores que aprendió el modelo. Guardarlo también permite comprobar sus predicciones y reproducir la evaluación sobre los mismos datos.

**Lo que mostró la tabla del paso 5:**

| Modelo | Semilla | Huella del CSV | Árboles | MAE de prueba (USD) |
|---|---:|---|---:|---:|
| Gradient boosting | 7 | `4800204d50c0` | 100 | 1.1867 |
| Gradient boosting | 42 | `4800204d50c0` | 100 | 1.2754 |
| Bosque aleatorio | 42 | `4800204d50c0` | 200 | 1.3016 |

El notebook guarda el `run_id` y los segundos de cada corrida. Los dos gradient boosting comparten la huella y la configuración, pero se midieron en viajes de prueba distintos.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

NO SE REALIZO LA ACTIVIDAD EN CLASE

**Tu razonamiento:**

NO SE REALIZO LA ACTIVIDAD EN CLASE

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

NO SE REALIZO LA ACTIVIDAD EN CLASE

## Ejercicio 2: comparar con evidencia y elegir

Solo o en pareja. Notebook: [`starter/ejercicio2_comparar_y_elegir.ipynb`](./starter/ejercicio2_comparar_y_elegir.ipynb), sobre el mismo `viajes_features.csv`. Mismo esqueleto del Ejercicio 1, con los cinco modelos de la Semana 10 en un experimento propio. Los pasos 1 a 3 tienen `TODO`; los pasos 4 y 5 solo tienen la comprobación. Complétalos hasta que todas digan `OK`.

| Modelo | MAE entrenamiento (USD) | MAE prueba (USD) |
|---|---:|---:|
| Red neuronal | 1.0882 | 1.1695 |
| Gradient boosting | 1.0705 | 1.2754 |
| Bosque aleatorio | 0.4739 | 1.3016 |
| Ridge | 2.4939 | 2.5565 |
| Línea base | 13.1998 | 12.5308 |

El modelo recuperado reprodujo el MAE de la corrida ganadora. Los cinco pasos dieron `OK`.

**Respuesta 1:** ¿qué modelo quedó primero en el registro, y por cuánto le gana al segundo?

El mejor modelo fue la red neuronal, con un MAE de prueba de 1.1695, seguida de Gradient Boosting con 1.2754. La diferencia fue de aproximadamente 0.1058 dólares por viaje a favor de la red neuronal.

**Respuesta 2:** el paso 5 carga el modelo ganador desde el registro y vuelve a calcular su error. ¿Qué te garantiza que coincida con el número registrado? ¿Qué no te garantiza sobre ese modelo?

El modelo recuperado conserva los parámetros aprendidos y las transformaciones del pipeline original. Al evaluarlo sobre los mismos datos de prueba y con la misma métrica, reproduce el MAE registrado de 1.169505. Esto comprueba que el modelo se guardó y recuperó correctamente, pero no garantiza que obtenga el mismo rendimiento con otros datos ni que sea el mejor en cualquier situación.

**Respuesta 3:** si mañana alguien cambia una fila de `viajes_features.csv` y vuelve a entrenar, ¿cómo lo notarías mirando solo el registro?

Compararía la huella del archivo registrada en las corridas. Si alguien modifica una fila de `viajes_features.csv`, su huella debería cambiar, aunque el archivo conserve el mismo nombre. Esto permitiría identificar que las corridas utilizaron versiones diferentes del dataset.

**Si terminas antes:** abre la interfaz de MLflow (pestaña **Ports**, puerto 5050), entra al experimento `tarifa-taxis-comparacion`, selecciona las cinco corridas y compáralas lado a lado con **Compare**. Además del error, ¿qué te dice el registro de la red neuronal que no te diría una tabla escrita a mano?

Además del error, MLflow permite revisar los hiperparámetros de la red neuronal, como sus 64 neuronas ocultas, el optimizador Adam, la tasa de aprendizaje y el límite de 1000 iteraciones. También registra la semilla de división, la huella de los datos y el tiempo de entrenamiento. Esto nos permite conocer las condiciones de la corrida, comparar su costo con otros modelos y recuperar el modelo entrenado.


## Ejercicio 3: el registro de tu proyecto

[Archivos del Ejercicio 3](desarrollo/ejercicio3/README.md)


Ejecutar el [notebook del registro](desarrollo/ejercicio3/ejercicio3_experimentos_proyecto.ipynb) desde `desarrollo/ejercicio3/` con las [dependencias del proyecto](../semana-12-sesion-01/desarrollo/ejercicio3/requirements.txt), que fijan MLflow 2.17.2 y scikit-learn 1.7.2. Por defecto crea `registro_depreciacion.db`. La tabla se limita a las cuatro corridas de la ejecución actual. [Exportación de la repetición](desarrollo/ejercicio3/corridas_proyecto.csv)


Usa tu `pipeline_proyecto.py` y los modelos que entrenaste en las dos sesiones de la Semana 10. Esta vez no hay plantilla.

### Entregable 1: `experimentos_proyecto.ipynb`

Un notebook, al lado de tu `pipeline_proyecto.py`, que importe de ahí la preparación y la división y registre en MLflow, en un experimento con el nombre de tu proyecto, una corrida por cada modelo de la Semana 10 (línea base, modelo lineal, ensamblaje, red neuronal). Cada corrida registra:

- Los hiperparámetros del modelo.
- Cómo se dividieron los datos (la semilla, o la fecha de corte si divides por fecha) y la huella del archivo de datos.
- La métrica de tu proyecto en entrenamiento y en prueba, y los segundos de entrenamiento.
- El pipeline entrenado, como artefacto.

Al final, el notebook marca la corrida que eliges como final (`candidato` = `final`), carga su modelo desde el registro y comprueba que reproduce la métrica registrada.

### Entregable 2: `corridas_proyecto.csv`

La tabla de corridas de tu experimento, exportada con `mlflow.search_runs(...).to_csv("corridas_proyecto.csv", index=False)` desde el mismo notebook. Antes de hacer commit, borra las corridas de prueba del experimento de tu proyecto (en la interfaz de MLflow: selecciónalas y **Delete**), reinicia el kernel y corre todo: la tabla tiene que salir de una corrida completa.

### Entregable 3: la decisión

**¿Qué modelo elegiste como final? Escribe su `run_id` y los números del registro que sostienen la decisión.**

En la repetición elegimos gradient boosting. Su `run_id` fue `17b7cd62f29b46779b96e2717c126f14`. Obtuvo 0,6985 de balanced accuracy, 0,3968 de F1, 0,2807 de precisión y 0,6766 de recall. La red quedó segunda con 0,6848. El notebook recuperó el modelo ganador y volvió a medir 0,6984766745. Una repetición crea identificadores nuevos.

**Si otra persona clona tu repositorio, ¿qué necesita para obtener exactamente el mismo número? ¿Qué de eso quedó registrado en MLflow y qué no?**

Necesitaría el mismo dataset, el código del pipeline, las versiones de las librerías y las configuraciones utilizadas para entrenar. MLflow registra la huella SHA-256 del archivo, las fechas de la división temporal, los hiperparámetros, las métricas y el modelo entrenado. Sin embargo, la huella no permite recuperar los datos originales y los artefactos de MLflow están almacenados localmente, fuera del repositorio. Para reproducir exactamente el entrenamiento también sería necesario conservar el entorno y controlar las posibles fuentes de aleatoriedad.

## Antes de la próxima sesión

**Lectura:** ["How Metrics (and LLMs) Can Trick You: A Field Guide to Paradoxes"](https://singularityfeed.com/how-metrics-and-llms-can-trick-you-a-field-guide-to-paradoxes/), copia en Singularity Feed.

Hoy elegiste el modelo con menor error sobre los 595 viajes de prueba. ¿Cuánto cambiaría ese error si la división hubiera sido otra? ¿Lo viste en algún lado del registro?

La red ganadora se midió con una sola división fija. MLflow guardó la semilla y su MAE, por lo que habría que entrenarla con otras divisiones para medir cuánto varía. En el primer ejercicio, el MAE del gradient boosting pasó de 1,2754 a 1,1867 USD al usar otra semilla.

## Nota sobre el proyecto de laboratorio

Por el avance asíncrono de los laboratorios y del proyecto definitivo, este ejercicio usa la versión simplificada iniciada en 08-02.
