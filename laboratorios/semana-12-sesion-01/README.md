# Semana 12, Sesión 1: Patrones de despliegue: ¿batch u online?

> Objetivo de la sesión: elegir entre servir el modelo de tu proyecto en modalidad batch o en modalidad online, justificando la decisión según la latencia que exige el caso de uso propuesto, y proteger con pruebas automáticas, que corren en cada cambio, el código que lo sirve.

**Lectura previa de esta sesión:** ["MLOps: Batch vs Online ML Systems"](https://medium.com/mlops-republic/mlops-batch-vs-online-ml-system-cbacee834837), MLOps Republic. [Lectura alternativa sobre inferencia por lotes y en línea](https://cloud.google.com/discover/what-is-batch-inference), Google Cloud.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Chip Huyen, capítulo 7 (despliegue de modelos y servicio de predicción).

## Requisitos antes de esta sesión

**Solución.** Instalar [las dependencias](./desarrollo/requirements.txt) con Python 3.12. En `desarrollo/ejercicio1/` ejecutar `python entrenar.py`, `python predecir_lote.py` y `python -m pytest -q`. En `desarrollo/ejercicio2/` ejecutar `python entrenar_fraude.py`, `python puntuar_pagos.py` y `python comprobar.py`. Con Docker, desde `desarrollo/` se puede usar `docker compose run --build --rm ejercicio1` o `ejercicio2`. Los CSV de tarifas, pagos y cola quedan en `desarrollo/output/ejercicio1/` y `desarrollo/output/ejercicio2/`, según el ejercicio.

Hoy se agregan tres herramientas: joblib (guardar un modelo entrenado en un archivo), pytest (pruebas automáticas) y GitHub Actions (integración continua). Las librerías nuevas ya están en `requirements.txt`, junto con FastAPI para la sesión siguiente. Sincroniza tu fork y reconstruye el contenedor ("Rebuild Container"), como en la Semana 11. Comprueba desde una terminal:

```
bash .devcontainer/verificar.sh
```

Debe mostrar `pytest 8.3.3` y `fastapi 0.115.4`.

Los laboratorios de hoy son scripts, no notebooks: lo que producen corre sin nadie mirando. Cada ejercicio entrena primero su modelo con un script que ya viene completo (`entrenar.py`), que lo guarda en un archivo `.joblib` dentro de la carpeta del ejercicio. Ese archivo no se sube al repositorio (`*.joblib` está en `.gitignore`).

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué distingue un sistema de predicción batch de uno online? Da un ejemplo de cada uno.**

Un lote calcula predicciones para un conjunto conocido y guarda el resultado, por ejemplo, tarifas de viajes reservados para mañana. En línea, un servicio calcula cada predicción cuando llega el caso, como una evaluación de fraude al cobrar.

**¿Qué limitación tiene el sistema batch que el online resuelve, y qué cuesta resolverla?**

Un lote solo puede puntuar los casos y datos disponibles al ejecutarse. La respuesta en línea incorpora casos nuevos al momento y exige mantener la API disponible, controlar la latencia y dimensionarla para picos de tráfico.

## Pregunta de apertura

La app de taxis usa dos modelos: uno estima la tarifa antes de pedir el viaje, otro decide si un pago es fraude. ¿Alguno de los dos se podría calcular una vez por noche para todos los casos posibles? ¿Cuál tiene que responder en el momento, y en cuánto tiempo?

La tarifa por lotes sirve para reservas conocidas. Un origen y destino que el usuario acaba de elegir necesitan una estimación en línea. El fraude tiene que responder antes de autorizar el pago si queremos intervenir en el cobro. En ese caso reservaría decenas de milisegundos para el modelo.

## Ejercicio 1: la tarifa de los viajes programados, por lotes

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). La app permite reservar un viaje para el día siguiente. Cada noche, [`predecir_lote.py`](./starter/ejercicio1/predecir_lote.py) estima la tarifa de los 60 viajes reservados en [`viajes_programados.csv`](./starter/ejercicio1/viajes_programados.csv) con la red neuronal que elegiste en la Semana 11, y deja las estimaciones en una tabla que la app lee por la mañana. [`test_predecir_lote.py`](./starter/ejercicio1/test_predecir_lote.py) tiene sus pruebas. Los 5 `TODO`: cargar el modelo, estimar, armar la tabla de salida y dos pruebas.

Desde la carpeta del ejercicio, corre todo una vez antes de tocar nada:

```
python entrenar.py
python predecir_lote.py
pytest -v
```

**Respuesta 1 (antes de los TODO):** sin resolver, `predecir_lote.py` escribe una tabla con una sola columna, y `pytest` dice `1 failed, 2 passed`. ¿Cómo pueden pasar dos pruebas si el script no estima ninguna tarifa?

Dos funciones de prueba tenían código preparatorio, pero ningún `assert`. Pytest las dio por aprobadas al acabar sin una excepción. La que comprobaba las columnas sí detectó que faltaban la tarifa y la versión.

**Respuesta 2 (TODO 1 y 2):** 4 de los 60 viajes no tienen pasajeros y 2 no tienen método de pago. ¿Esperas que el script falle en esos viajes, que los salte, o que les estime una tarifa? ¿Por qué?

El lote estima los 60 viajes. El pipeline imputa pasajeros con la mediana de entrenamiento y el método de pago con la categoría más frecuente. Las pruebas comprueban que ningún viaje quede sin estimación.

**Respuesta 3 (TODO 3):** todas las filas de la tabla llevan la misma `version_modelo`. ¿Para qué guardarla en cada fila?

La fila puede salir de la tabla, juntarse con otro lote o llegar sola a un reclamo. Con la versión en esa fila todavía sabemos qué modelo produjo la tarifa.

**Respuesta 4 (TODO 4 y 5):** antes de escribir las dos pruebas, ¿qué cambio en `predecir_lote.py` haría fallar la del `TODO 4`? ¿Y la del `TODO 5`?

Si el script ordena los viajes o descarta una fila, falla la prueba de orden y cantidad. Si deja sin tarifa al viaje incompleto o escribe una versión distinta de la que recibió, falla la segunda.

**Lo que mostró el lote:**

El lote devolvió 60 tarifas de 4.67 a 70.26 USD. Los viajes sin pasajeros (90023, 90024, 90025 y 90048) recibieron 33.94, 29.88, 25.80 y 17.58 USD, respectivamente. Las tres pruebas pasaron. La huella identifica el archivo concreto que cargó el lote. En esta revisión fue `8749088b4c74` en la corrida local y `146752019a2d` en Docker, con las mismas tarifas.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

NO SE REALIZO LA ACTIVIDAD EN CLASE

**Tu razonamiento:**

NO SE REALIZO LA ACTIVIDAD EN CLASE

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

NO SE REALIZO LA ACTIVIDAD EN CLASE

## Ejercicio 2: la cola de revisión de fraude

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). Cada madrugada, [`puntuar_pagos.py`](./starter/ejercicio2/puntuar_pagos.py) calcula la probabilidad de fraude de los 300 pagos de ayer ([`pagos_ayer.csv`](./starter/ejercicio2/pagos_ayer.csv)) con el gradient boosting de la Semana 11, y arma la cola de revisión manual con los pagos que alcanzan el umbral de 0.10 que elegiste ese día. Mismo esqueleto del Ejercicio 1: los pasos 1 a 3 tienen `TODO`; el paso 4 (la cola) y el paso 5 (las pruebas de [`test_puntuar_pagos.py`](./starter/ejercicio2/test_puntuar_pagos.py)) solo tienen un comentario que dice qué hacer. Primero `python entrenar_fraude.py`; después resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`.

**Respuesta 1:** ¿cuántos pagos quedaron en la cola de revisión? ¿Cuántos fraudes esperarías encontrar en los 300 pagos, si la proporción es la de la Semana 11?

Con umbral 0.10 quedaron 26 de 300 pagos para revisión. A la proporción histórica de 295 fraudes en 6 000 pagos, esperaríamos alrededor de 15 fraudes en total. La cola también contiene pagos legítimos.

**Respuesta 2:** este modelo corre por lotes, una vez al día. ¿Qué pierde la empresa por no evaluar cada pago en el momento en que ocurre? ¿Qué tendría que pasar con la revisión para que eso importe?

Durante el día podrían completarse cobros sospechosos y la revisión llegaría recién al día siguiente. Evaluar al cobrar sirve si el proceso puede intervenir a tiempo, por ejemplo, pedir una verificación adicional antes de autorizar.

**Respuesta 3:** la prueba de la cola de revisión arma su propia tabla de cuatro pagos con probabilidades escritas a mano, en vez de usar el modelo. ¿Qué gana la prueba con eso?

La tabla de cuatro pagos fija el resultado esperado, comprueba el orden y prueba el caso justo en 0.10. Un cambio en el entrenamiento no altera esa prueba de la regla.

**Si terminas antes:** sube `UMBRAL` a 0.50 y vuelve a correr `puntuar_pagos.py`. ¿Cuántos pagos quedan en la cola? ¿Siguen pasando todas las pruebas? ¿Por qué?

Al filtrar con 0.50 quedan 13 pagos, frente a los 26 con 0.10. Las pruebas siguen pasando porque pasan su propio umbral a la función y comprueban el filtrado, no el valor de la constante.

## Ejercicio 3: el despliegue y las pruebas de tu proyecto

[Archivos del Ejercicio 3](desarrollo/ejercicio3/README.md)


La [solución del proyecto](desarrollo/ejercicio3/README.md) incluye el [plan de despliegue](desarrollo/ejercicio3/docs/despliegue.md) y las [pruebas del pipeline](desarrollo/ejercicio3/modelado/test_pipeline_proyecto.py). La [guía de traslado](desarrollo/ejercicio3/ci/README.md) explica cómo integrar el [workflow preparado](desarrollo/ejercicio3/ci/pruebas.yml) en el repositorio final.


Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md). Esta vez no hay plantilla.

### Entregable 1: `docs/despliegue.md`

Una página que diga si tu modelo se sirve por lotes o en línea, y por qué:

- Qué decisión habilita la predicción, quién la usa y cuánto tiempo puede esperar por ella (un número: milisegundos, horas, un día).
- Cuántos casos distintos hay que predecir, y si se conocen de antemano.
- Qué datos necesitan tus features en el momento de predecir, y si están disponibles en ese momento.
- Qué se pierde con el patrón que descartas.

### Entregable 2: las primeras pruebas de tu proyecto

Un archivo `psets/proyecto/modelado/test_pipeline_proyecto.py` con al menos tres pruebas sobre tu `pipeline_proyecto.py`, cada una con al menos un `assert`. Las pruebas arman sus propios datos (un `DataFrame` de pocas filas escrito a mano), no leen tu archivo de `data/`: en GitHub Actions ese archivo no existe. Ideas de qué probar: que la columna objetivo no está entre las que recibe el modelo; que una feature calculada da el valor que sabes calcular a mano; que una feature que mira hacia atrás en el tiempo no usa una fila del futuro; que la preparación acepta una categoría que no vio al entrenar.

Comprueba desde la raíz de tu fork que pasan, con el mismo comando que va a usar GitHub:

```
pytest psets/proyecto -v
```

### Entregable 3: la integración continua de tu fork

En cada push y pull request, GitHub instala las dependencias de `psets/proyecto/requirements.txt` con Python 3.11 y ejecuta `python -m pytest psets/proyecto -v`. La corrida falla si pytest no encuentra pruebas. El resultado aparece en la pestaña **Actions**. [Workflow del proyecto](../../.github/workflows/pruebas.yml)

**Pega el enlace a la ejecución de GitHub Actions donde pasan tus pruebas:**

Pasaron las ocho pruebas de pipeline y servicio en el commit `9690c01`. [Corrida verde en GitHub Actions](https://github.com/iCebka/data-science-end-to-end/actions/runs/48961781368/job/150592417910)

**¿Qué patrón elegiste para tu proyecto, y qué número de latencia lo decide?**

Elegimos un lote nocturno. Fichajes necesita la lista dentro de las 24 horas siguientes a una nueva valoración. Los casos llegan como filas identificadas por jugador y fecha. El lote usa las características que ya están disponibles en ese momento.

**Rompe a propósito una de tus pruebas (cambia un valor esperado), haz push y mira qué pasa en GitHub. Después arréglala. ¿Qué te dijo GitHub, y dónde lo viste?**

En la rama `evidencia-actions`, el commit `567b57a` cambió el resultado esperado de `[0, 1, 1]` a `[0, 0, 1]` en `test_features_y_dato_faltante`. El jugador de 30 años cumple la condición `EDAD_ANIOS >= 30`, así que el segundo valor que devuelve el pipeline es `1`. En el paso **Correr las pruebas de psets/proyecto**, pytest señaló la aserción y reportó una prueba fallida y siete aprobadas. [Corrida roja en GitHub Actions](https://github.com/iCebka/data-science-end-to-end/actions/runs/48961436541/job/150591328954)

El revert restauró el resultado esperado `[0, 1, 1]`.

## Antes de la próxima sesión

**Lectura:** ["Journey to Full-Stack Data Scientist: Model Deployment"](https://medium.com/data-science/journey-to-full-stack-data-scientist-model-deployment-f385f244ec67), Towards Data Science.

Hoy la app lee las tarifas de una tabla calculada de noche. Pero cuando un pasajero escribe un destino que no estaba reservado, no hay ninguna fila que leer. ¿Qué tendría que existir para que la app le pregunte al modelo en ese momento, y qué le mandaría?

Haría falta una API de predicción. La app le mandaría la fecha y hora, las zonas y los demás datos que ya conoce, como la distancia estimada y los pasajeros. La respuesta incluiría la tarifa estimada.

## Nota sobre el proyecto de laboratorio

Por el avance asíncrono de los laboratorios y del proyecto definitivo, este ejercicio usa la versión simplificada iniciada en 08-02.
