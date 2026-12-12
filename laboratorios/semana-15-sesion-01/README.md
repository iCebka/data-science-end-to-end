# Semana 15, Sesión 1: Ética operativa y criterios de retirada de modelos

> Objetivo de la sesión: argumentar bajo qué criterios operativos y éticos el modelo de tu proyecto, u otro caso real discutido en clase, debería ajustarse o retirarse de producción.

**Lectura previa de esta sesión:** ["AI Model Lifecycle Management: From Development to Decommissioning"](https://blog.cognitiveview.com/ai-model-lifecycle-management-from-development-to-decommissioning/), CognitiveView. [Guía complementaria sobre retirada de sistemas](https://airc.nist.gov/airmf-resources/playbook/manage/), NIST.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 11: The Human Side of Machine Learning.

## Requisitos antes de esta sesión

**Solución.** Instalar [las dependencias](./desarrollo/requirements.txt) con Python 3.12. Ejecutar `python criterio_retirada.py` en `desarrollo/ejercicio1/`. En `desarrollo/ejercicio2/`, ejecutar `python comprobar.py` y `python criterio_fraude.py`.

Nada nuevo que instalar. Los dos ejercicios usan los datos de noviembre de la Semana 13: los viajes con la tarifa estimada y la cobrada, y los pagos con sus contracargos.

## Antes de empezar

A partir de la lectura previa:

**¿En qué fases divide el artículo la vida de un modelo? ¿Qué dice sobre cuándo hay que retirarlo y qué hay que hacer al retirarlo?**

El artículo divide el ciclo en desarrollo y entrenamiento, evaluación, despliegue y monitoreo, mantenimiento y retirada. Si el modelo queda obsoleto o incumple requisitos, se documenta el motivo de la retirada, se decide qué datos se conservan y se deja registro para auditoría. [Guía complementaria sobre retirada de sistemas](https://airc.nist.gov/airmf-resources/playbook/manage/), NIST.

**El artículo dice que un modelo se retira cuando queda obsoleto o deja de cumplir una norma. ¿Alcanza eso para decidir, un lunes cualquiera, si el modelo de tu proyecto se apaga?**

Para decidir un lunes hace falta fijar una métrica, un umbral y un período de observación. También debe quedar escrito quién decide y cómo priorizará Fichajes sus revisiones durante la retirada.

## Pregunta de apertura

La sesión pasada te pregunté bajo qué condición apagarías el modelo de tu proyecto, y quién tendría que enterarse. Escribe tu respuesta de entonces, o la de hoy si cambió.

Para el proyecto de depreciación, retiraría la lista automática si durante dos meses consecutivos con etiquetas maduras su costo por mil iguala o supera el de no emitir alertas, con al menos 200 valoraciones etiquetadas por mes. Datos verificaría los números y Fichajes decidiría el retiro y avisaría a quienes usan el lote.

## Ejercicio 1: el criterio de la tarifa, en código

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`tarifas_noviembre.csv`](./starter/ejercicio1/tarifas_noviembre.csv) son los mismos 1156 viajes de la sesión pasada. [`criterio_retirada.py`](./starter/ejercicio1/criterio_retirada.py) aplica, semana por semana, un criterio escrito en las constantes del principio: cuándo se reentrena el modelo, cuándo se apaga y qué zonas hay que revisar. Los 4 `TODO`: el ajuste, el retiro, las zonas y la decisión.

```
python criterio_retirada.py
```

**Respuesta 1 (TODO 1 y 2):** el 47% de los pasajeros pagó más de 20% sobre lo estimado en la semana del 16 de noviembre. ¿Apagarías el modelo esa misma semana, o esperarías a la siguiente? ¿Qué pierdes en cada caso?

Con la regla del ejercicio, la semana del 16 dispara ajuste y la del 23, retirada. Esperar permite comprobar que el daño persiste; durante esa semana más pasajeros pueden recibir una estimación baja. Revisaría el aumento desde el primer aviso.

**Respuesta 2 (TODO 3):** antes del aumento del 16 de noviembre, el modelo parecía funcionar: solo 4.4% de los pasajeros pagaba más de 20% sobre lo estimado. ¿Crees que eso vale igual para todas las zonas de origen? ¿Cuál esperas que esté peor, y por qué?

El 4.4 % es un promedio. Viajes de una zona pueden tener características que el modelo aprendió peor. En la corrida salió Harlem: 39 viajes y 10.3 % con ese desvío.

**Respuesta 3 (TODO 4):** la tabla final dice `ajustar` en la semana del 16 y `retirar` en la del 23. ¿Qué tiene que pasar el día que el script dice `retirar`? ¿Qué ve el pasajero en la app a partir de ese momento?

Operaciones activa el procedimiento de respaldo y deja constancia de la versión retirada. Mientras se corrige, la app puede mostrar la tarifa oficial cuando esté disponible o indicar que no tiene una estimación para ese viaje.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

NO SE REALIZO LA ACTIVIDAD EN CLASE

**Tu razonamiento:**

NO SE REALIZO LA ACTIVIDAD EN CLASE

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

NO SE REALIZO LA ACTIVIDAD EN CLASE

## Ejercicio 2: el criterio del fraude

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). Los pagos de noviembre de la Semana 13, con un archivo nuevo, [`tarjetas.csv`](./starter/ejercicio2/tarjetas.csv), que dice si cada tarjeta es nacional o extranjera. Hoy es 14 de diciembre. [`criterio_fraude.py`](./starter/ejercicio2/criterio_fraude.py) tiene los mismos pasos del Ejercicio 1, con el recall en vez del MAE, el costo semanal de la Semana 14 en vez de los pasajeros que pagan de más, y el origen de la tarjeta en vez de la zona. Los pasos 1 a 3 tienen `TODO`. Los pasos 4 (la decisión) y 5 (nuevo: las semanas que todavía no se pueden juzgar) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python criterio_fraude.py`.

**Respuesta 1:** ¿qué decisión te dio la semana del 23 de noviembre? ¿Por qué el script no la juzga todavía, si su recall ya está calculado?

El reporte del 14 de diciembre dice `esperar` para la semana del 23. Los contracargos que aún pueden llegar cambian el total de fraudes y el costo. Su recall de ese día es provisional.

**Respuesta 2:** ¿qué origen de tarjeta te salió para revisar? Ponlo en la unidad de quien paga: de cada 100 compras legítimas de ese grupo, ¿a cuántas el sistema las manda a revisión? ¿Y en el total?

Salió la tarjeta extranjera. De cada 100 pagos legítimos de ese grupo, cerca de 10 fueron a revisión, frente a unos 3.5 de cada 100 pagos legítimos en total. El grupo tuvo 244 pagos legítimos.

**Respuesta 3:** ese grupo aparece en las semanas en que el modelo funcionaba bien: el recall era 0.77 y 0.74. ¿Ajustar, retirar o seguir igual? ¿Quién tendría que decidirlo, y qué necesita saber?

Abriría una revisión del grupo y del costo antes de cambiar el servicio. Fraude y Operaciones necesitan saber si la diferencia persiste, cuántos pagos legítimos perjudica y qué pasa con la detección al ajustar el umbral.

**Si terminas antes:** cambia `HOY` a `"2026-12-21"` y corre de nuevo. ¿Qué cambia en la semana del 23, y por qué una semana de espera cambió la decisión?

Al 21 de diciembre la semana del 23 ya está madura. Pasó de 66 a 82 fraudes confirmados y el costo subió de 1 717 a 2 056 USD. Como las semanas del 16 y del 23 superan el doble de 867 USD, la decisión pasa de `esperar` a `retirar`.

## Ejercicio 3: el criterio de retirada de tu proyecto

[Archivos del Ejercicio 3](desarrollo/ejercicio3/README.md)


El [criterio de retirada](desarrollo/ejercicio3/docs/criterio_retirada.md) fija el reemplazo manual, las señales, los responsables y las condiciones para volver a producción. Cita el [desempeño mensual](desarrollo/ejercicio3/monitoreo/desempeno.csv) y las [omisiones por edad](desarrollo/ejercicio3/monitoreo/grupos.csv).


Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md). Esta vez no hay plantilla.

### Entregable: `docs/criterio_retirada.md`

- **Qué reemplaza al modelo** si se apaga: la línea base de tu PSet 3, una regla o el proceso de antes, y qué pierde quien usa las predicciones mientras tanto.
- **Las condiciones**, cada una con su respuesta (revisar, ajustar o retirar), una métrica que tu monitoreo ya registra (la de desempeño, la de deriva o una de sistema), el umbral, cuántos períodos seguidos tiene que cumplirse y por qué ese número.
- **Al menos una condición por grupo:** el grupo de tus datos donde un error del modelo cae sobre alguien distinto (una zona, un tipo de cliente, un producto), con su métrica desagregada y el mínimo de casos para juzgarlo. Si en tu proyecto ninguno aplica, explica por qué.
- **Qué riesgo justifica cada condición:** operativo (lo que cuesta un error) o ético (a quién perjudica y si puede reclamar).
- **Quién decide y quién se entera** en cada respuesta, y qué tiene que cumplir una versión nueva para volver a producción.
- **Lo que tu criterio no ve:** una situación en que el modelo empeora sin que ninguna condición se cumpla.

**¿Qué condición de tu criterio se hubiera cumplido ya, con los datos de tu monitoreo de las Semanas 13 y 14?**

La tasa de alertas cambió de 4,2 % a 23,7 %, por encima de los 10 puntos previstos para revisar entradas. La diferencia de omisiones por edad también cruza el criterio de ajuste. El costo de febrero superó al de no emitir alertas, pero marzo quedó por debajo de su referencia. Julio aún tenía un caso pendiente. No se observan dos meses maduros consecutivos que activen la retirada.

**¿En qué grupo de tus datos el error del modelo perjudica más, y por qué ese y no otro?**

El mayor perjuicio medido aparece en los menores de 30. Omitimos el 82,8 % de 134 depreciaciones maduras, frente al 20,7 % de 87 en jugadores de mayor edad y el 58,4 % del total. El umbral de alerta y el peso que tiene la edad en este conjunto influyen en la cobertura. Para el próximo trabajo, comprobaría si la diferencia persiste por liga y cobertura histórica y mediría cuánto esfuerzo requeriría bajar el umbral.

## Antes de la próxima sesión

**Sin lectura nueva.** La próxima sesión es el Laboratorio Integrador II: el recorrido de las Semanas 8 a 15 (warehouse en DuckDB, entrenamiento, registro, predicción por lotes, monitoreo y criterio de retirada) en un solo proyecto, sobre reservas de hotel. Llega con MLflow respondiendo en tu Codespace (`bash .devcontainer/mlflow-server.sh` desde la raíz si no responde). El PSet 4 vence ese día.

## Nota sobre el proyecto de laboratorio

Por el avance asíncrono de los laboratorios y del proyecto definitivo, este ejercicio usa la versión simplificada iniciada en 08-02.
