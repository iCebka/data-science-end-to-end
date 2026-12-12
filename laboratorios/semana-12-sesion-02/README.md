# Semana 12, Sesión 2: Despliegue de modelos como servicio de predicción

> Objetivo de la sesión: exponer el modelo entrenado de tu proyecto como un servicio de predicción mediante una API, empaquetado en un contenedor, con pruebas de su contrato de entrada y salida.

**Lectura previa de esta sesión:** ["Journey to Full-Stack Data Scientist: Model Deployment"](https://medium.com/data-science/journey-to-full-stack-data-scientist-model-deployment-f385f244ec67), Towards Data Science.

**Referencia de esta sesión:** [Machine Learning Zoomcamp, Módulo 5 (DataTalksClub)](https://github.com/DataTalksClub/machine-learning-zoomcamp).

## Requisitos antes de esta sesión

**Solución.** Instalar [las dependencias](./desarrollo/requirements.txt) con Python 3.12. En cada carpeta de `desarrollo/`, ejecutar su script de entrenamiento y `python -m pytest -q`. Para levantar ambos servicios con sus modelos desde `desarrollo/`, usar `docker compose up --build` (tarifa en 8000, fraude en 8001). Si los puertos están ocupados, fijar `PUERTO_TARIFA` y `PUERTO_FRAUDE` al ejecutar Compose.

Nada nuevo que instalar: FastAPI y uvicorn ya llegaron con el contenedor reconstruido la sesión pasada. Los laboratorios de hoy son scripts y un `Dockerfile`. El servicio escucha en el puerto 8000: cuando lo levantes, aparece en la pestaña **Ports** como "Servicio de predicción (Semana 12)", y su documentación interactiva queda en la ruta `/docs` de ese puerto.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué pasos separan un modelo entrenado en un notebook de un modelo que otra aplicación puede usar?**

El artículo guarda el modelo entrenado, define cómo recibe y prepara la entrada, y lo conecta a una aplicación que otra persona puede usar. Después empaqueta aplicación, modelo y dependencias en una imagen. [Copia de la lectura](https://www.deepseekpro.org/guide/journey-to-full-stack-data-scientist-model-deployment/)

**¿Para qué usa el artículo un contenedor, si el servicio ya corre en la máquina de quien lo escribió?**

El contenedor lleva las dependencias y la orden de arranque juntas. Así otra máquina puede iniciar el mismo servicio aunque tenga otra versión de Python o de las librerías en el sistema.

## Pregunta de apertura

La sesión pasada, la app leía las tarifas de una tabla calculada de noche. Cuando un pasajero escribe un destino que no estaba reservado, no hay ninguna fila que leer. ¿Qué tendría que existir para que la app le pregunte al modelo en ese momento, y qué le mandaría?

Para un viaje nuevo, la app haría `POST /predecir` con fecha, hora, origen y destino. También enviaría distancia, pasajeros y método de pago si los conoce.

## Ejercicio 1: la tarifa, como servicio

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`servicio.py`](./starter/ejercicio1/servicio.py) es una API de FastAPI con dos rutas: `/salud`, que dice si el servicio está vivo y tiene su modelo, y `/predecir`, que recibe un viaje como JSON y devuelve la tarifa estimada. El viaje llega como lo conoce la app (fecha y hora, zonas, distancia, pasajeros, método de pago), y [`features_taxis.py`](./starter/ejercicio1/features_taxis.py) calcula el resto de las features igual que se calcularon para entrenar. [`test_servicio.py`](./starter/ejercicio1/test_servicio.py) prueba la API sin levantarla, y el [`Dockerfile`](./starter/ejercicio1/Dockerfile) la empaqueta. Los 5 `TODO`: el esquema de entrada, la predicción, dos pruebas y el comando del contenedor.

Desde la carpeta del ejercicio, corre todo una vez antes de tocar nada:

```
python entrenar.py
pytest -v
uvicorn servicio:app --port 8000
```

Con el servicio levantado, abre el puerto 8000 desde la pestaña **Ports**, agrega `/docs` a la dirección y prueba `/predecir` con **Try it out**. También desde otra terminal:

```
curl -X POST localhost:8000/predecir -H "Content-Type: application/json" -d '{"fecha_hora_inicio": "2026-11-05 08:30", "zona_origen": "Midtown", "zona_destino": "JFK Airport", "distancia_km": 26.4, "pasajeros": 2, "metodo_pago": "tarjeta"}'
```

**Respuesta 1 (antes de los TODO):** sin resolver, `/salud` dice que el modelo está cargado, `/predecir` responde 200 y `pytest` dice `3 passed`. ¿Qué de esa salida debería preocuparte?

El servicio devolvía 200 con una tarifa fija de 0 USD. Las pruebas incompletas tampoco comparaban la tarifa ni verificaban el rechazo de un viaje sin zona. Los tres resultados verdes daban poca información.

**Respuesta 2 (TODO 1):** con el esquema completo, ¿qué esperas que responda el servicio a un viaje sin `distancia_km`? ¿Y a uno sin `zona_origen`?

Sin distancia, el campo queda vacío y el pipeline lo imputa. Sin zona de origen, FastAPI devuelve 422 porque es un campo obligatorio.

**Respuesta 3 (TODO 2):** el modelo se entrenó con `hora_sin`, `hora_cos` y `es_hora_pico`, pero la app manda solo la fecha y hora. ¿Qué pasaría si el servicio calculara `es_hora_pico` con otras horas que las del entrenamiento?

Un viaje a la misma hora quedaría etiquetado de forma distinta en entrenamiento y al predecir. El modelo recibiría una entrada con otro significado. Por eso el servicio importa `agregar_features`.

**Respuesta 4 (TODO 3 y 4):** el código 422 del viaje sin zona de origen, ¿lo produce tu código o FastAPI? ¿La petición llega al modelo?

FastAPI valida el cuerpo de la petición con el esquema de Pydantic. Si falta `zona_origen`, devuelve 422 antes de llamar a la función que predice.

**Respuesta 5 (TODO 5):** construye y corre la imagen con el `CMD` sin resolver (`docker build -t servicio-tarifa .` y `docker run -p 8000:8000 servicio-tarifa`). El log dice que uvicorn está corriendo, pero `curl localhost:8000/salud` falla. ¿Por qué?

Uvicorn se enlaza por defecto a la interfaz local del contenedor. El puerto publicado llega por otra interfaz, así que el proceso debe escuchar en `0.0.0.0` dentro del contenedor.

**Lo que respondió el servicio:**

Para el viaje de ejemplo, `POST /predecir` devolvió `{"tarifa_estimada": 70.39}`. La prueba con el modelo constante devolvió 20.00 y la petición sin origen devolvió 422.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

NO SE REALIZO LA ACTIVIDAD EN CLASE

**Tu razonamiento:**

NO SE REALIZO LA ACTIVIDAD EN CLASE

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

NO SE REALIZO LA ACTIVIDAD EN CLASE

## Ejercicio 2: el fraude, en el momento del pago

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). La sesión pasada, los pagos se revisaban al día siguiente. Ahora la empresa quiere decidir en el momento del cobro si un pago va a revisión. [`servicio_fraude.py`](./starter/ejercicio2/servicio_fraude.py) expone el mismo gradient boosting en `/evaluar_pago`, que devuelve la probabilidad de fraude y la decisión. Mismo esqueleto del Ejercicio 1: los pasos 1 a 3 tienen `TODO` (el esquema, la probabilidad y la prueba del pago válido); el paso 4 (la decisión con el umbral) y el paso 5 (la prueba del pago sin monto) solo tienen un comentario. El `Dockerfile` ya está completo. Primero `python entrenar_fraude.py`; después resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`.

**Respuesta 1:** levanta el servicio y evalúa dos pagos: uno de madrugada, por app, con tarjeta nueva, dos intentos fallidos y ningún viaje previo; otro de la tarde, con tarjeta conocida y 22 viajes previos. ¿Qué probabilidad y qué decisión recibió cada uno?

El pago de madrugada obtuvo 0.9996 y quedó para revisión. El de la tarde obtuvo 0.0159 y siguió sin revisión. El umbral es 0.10.

**Respuesta 2:** el servicio devuelve la decisión (`revisar`) además de la probabilidad. ¿Qué gana la app con eso? ¿Qué tendría que cambiar si la empresa decide mañana que el umbral es 0.20?

La app puede obedecer `revisar` y deja la regla en un solo lugar. Para adoptar 0.20 hay que actualizar el umbral del servicio y volver a desplegarlo. El modelo puede seguir siendo el mismo.

**Respuesta 3:** el mismo pago, evaluado por este servicio y por el lote de la sesión pasada, ¿da la misma probabilidad? ¿Qué tiene que ser igual en los dos para que así sea?

Sí, si ambos cargan el mismo modelo, aplican la misma preparación y reciben los mismos datos. Para el primer pago del ejemplo, el lote y la API usan el mismo gradient boosting y la misma función de features.

**Si terminas antes:** manda a `/evaluar_pago` un pago con `"monto": "cuarenta"`. ¿Qué responde el servicio, y qué línea de `servicio_fraude.py` produce esa respuesta?

Devuelve 422. El campo `monto: float` obliga a que el valor se pueda convertir a número. La validación ocurre antes de llamar a `evaluar_pago`.

## Ejercicio 3: el servicio de tu proyecto

[Archivos del Ejercicio 3](desarrollo/ejercicio3/README.md)


El [servicio](desarrollo/ejercicio3/servicio/api.py) y sus [pruebas](desarrollo/ejercicio3/servicio/test_api.py) forman parte de la solución trasladable. La [guía de despliegue](desarrollo/ejercicio3/docs/despliegue.md#cómo-correr-el-servicio) explica la exportación desde MLflow, la construcción y el arranque de Docker.


Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el modelo final que registraste en MLflow (Semana 11). Esta vez no hay plantilla. Aunque tu proyecto se despliegue por lotes, el servicio también se construye: es la forma en que otro sistema (tu propio lote, un tablero, otra aplicación) le pide una predicción a tu modelo.

### Entregable 1: el servicio, en `psets/proyecto/servicio/`

- Un script que exporte tu modelo final desde MLflow a `servicio/modelo.joblib` (`mlflow.sklearn.load_model("runs:/<run_id>/modelo")` y `joblib.dump`). El archivo no se sube: se regenera con ese script.
- `servicio/api.py`, con `/salud` y una ruta de predicción. El esquema de entrada recibe los datos como los conoce quien llama, y el servicio calcula las features con las mismas funciones de tu `modelado/pipeline_proyecto.py`, importadas desde ahí (`from modelado.pipeline_proyecto import ...`), no copiadas.
- `servicio/Dockerfile` y `servicio/requirements.txt`, con la misma versión de scikit-learn con que entrenaste. La imagen se construye desde `psets/proyecto/`, porque necesita `modelado/` además de `servicio/`: `docker build -f servicio/Dockerfile -t <tu-servicio> .`

El servicio corre desde `psets/proyecto/`: `uvicorn servicio.api:app --port 8000`. El archivo [`psets/proyecto/conftest.py`](../../psets/proyecto/conftest.py) hace que las pruebas también encuentren `modelado/` desde ahí.

### Entregable 2: `servicio/test_api.py`

Al menos tres pruebas con `TestClient`: `/salud`, una predicción válida con un modelo de prueba (no tu `modelo.joblib`, que no existe en GitHub Actions) y una entrada inválida que recibe 422. El workflow de la sesión pasada ya corre todo lo que hay en `psets/proyecto`: en tu próximo push, GitHub corre también estas pruebas.

### Entregable 3: respuestas

En `proyecto/README.md`, agrega la sección **Cómo correr el servicio**: cómo se exporta el modelo, cómo se construye y se levanta el contenedor, y un ejemplo de petición con su respuesta.

**¿Qué datos recibe tu servicio, y cuáles de tus features calcula él mismo? ¿Cómo sabes que las calcula igual que en el entrenamiento?**

El servicio recibe el jugador y la fecha para rastrear la estimación, además de los datos y agregados disponibles al valorarlo. Calcula `ES_MAYOR_30` y `CAIDA_PREVIA_20` con `agregar_features` del pipeline. La prueba del servicio comprueba la característica de edad y las pruebas del pipeline cubren el límite de 30 años y la variación faltante.

**Pega una petición a tu servicio corriendo en el contenedor, y su respuesta:**

Se envió al contenedor la [petición reproducible](desarrollo/ejercicio3/servicio/ejemplo.json) con `curl --fail -H 'Content-Type: application/json' --data @servicio/ejemplo.json http://127.0.0.1:8085/predecir`. En la imagen con la versión 1 registrada en 13-01, la respuesta fue:

```json
{
  "id_prediccion": "c52e1bc32e4144c88deebe3d1ff3da66",
  "version_modelo": "1",
  "probabilidad_depreciacion": 0.689954,
  "revisar": false
}
```

La misma comprobación confirmó que un cuerpo vacío devuelve 422. El identificador de predicción se genera en cada llamada.

## Antes de la próxima sesión

**Lectura:** ["What Is Model Governance?"](https://www.ibm.com/think/topics/model-governance), IBM.

Tu servicio carga `modelo.joblib`, el archivo que exportaste hoy. Si la semana que viene reentrenas y vuelves a exportar, el archivo se reemplaza. Si mañana un usuario reclama por una predicción de hoy, ¿cómo sabrías qué modelo la produjo? ¿Y cómo volverías al modelo anterior si el nuevo resulta peor?

Guardaría el número de versión con cada predicción y conservaría las versiones anteriores en el registro. Si la nueva empeora, movería el alias a la versión anterior, volvería a exportar el archivo y desplegaría el servicio con ese archivo. Comprobaría en `/salud` que volvió a servir la versión esperada.

## Nota sobre el proyecto de laboratorio

Por el avance asíncrono de los laboratorios y del proyecto definitivo, este ejercicio usa la versión simplificada iniciada en 08-02.
