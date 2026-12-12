# Semana 14, Sesión 1: Monitoreo en producción II: deriva de datos y deriva conceptual

> Objetivo de la sesión: distinguir deriva de datos de deriva conceptual en el modelo de tu proyecto, y diseñar una alerta que detecte cuál de las dos lo está degradando.

**Lectura previa de esta sesión:** ["Data Drift vs. Concept Drift and Why Monitoring for Them is Important"](https://medium.com/whylabs/data-drift-vs-concept-drift-and-why-monitoring-for-them-is-important-a68c08b141f0), WhyLabs.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 9: Continual Learning and Test in Production.

## Requisitos antes de esta sesión

**Solución.** Instalar [las dependencias](./desarrollo/requirements.txt) con Python 3.12. Abrir [el notebook de deriva](./desarrollo/ejercicio1/ejercicio1_deriva.ipynb) desde su carpeta. Para el segundo ejercicio, seguir los comandos desde `desarrollo/ejercicio2/` o usar `docker compose run --build --rm ejercicio2` desde `desarrollo/`. El contenedor guarda `referencia_deriva.json` en `desarrollo/output/ejercicio2/`.

Nada nuevo que instalar. El Ejercicio 1 es un notebook (simula la deriva y elige el umbral); el Ejercicio 2, un script del servicio (la alerta queda ahí, corriendo con cada predicción).

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es la deriva de datos y qué es la deriva conceptual? Da un ejemplo de cada una.**

La deriva de datos cambia la distribución de las entradas, como un feriado con más viajes al aeropuerto. La conceptual cambia la relación entre las entradas y el resultado, como subir la tarifa por kilómetro para los mismos viajes.

**¿Por qué el artículo dice que hay que monitorear las dos, y no solo el desempeño del modelo?**

Las distribuciones de entrada permiten detectar cambios antes de recibir etiquetas. El desempeño mide si el servicio sigue acertando cuando llegan los cobros y puede revelar cambios que las entradas no muestran.

## Pregunta de apertura

Desde el 16 de noviembre, el modelo de la tarifa se equivoca casi cuatro veces más que en prueba. Los viajes que recibe son del mismo tipo que los de octubre: las mismas zonas, las mismas distancias, las mismas horas. ¿Qué cambió, entonces? ¿Lo hubieras detectado mirando solo los viajes que llegan?

A partir del 16 de noviembre cambió la tarifa cobrada para viajes del mismo tipo. Las zonas, distancias y horas pueden quedar estables. Para verlo hace falta la tarifa real.

## Ejercicio 1: ¿deriva de datos o deriva conceptual?

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`ejercicio1_deriva.ipynb`](./starter/ejercicio1/ejercicio1_deriva.ipynb) entrena la versión 1 del modelo de la tarifa y simula semanas de 300 viajes: semanas normales, semanas de feriado con más viajes al aeropuerto (deriva de datos) y semanas con un aumento de la tarifa por taxímetro (deriva conceptual). Para cada una mide el PSI de dos features contra los viajes de entrenamiento y el MAE del modelo. Los 4 `TODO`: la fórmula del PSI, medir 200 semanas normales, y las dos derivas simuladas.

Corre todas las celdas antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1 y 2):** antes de medir las semanas normales, ¿qué PSI esperas para una semana en la que nada cambió? Después de medirlas: ¿cuál fue el máximo en 200 semanas?

Esperaba un PSI pequeño por variación muestral. En 200 semanas normales el máximo de distancia fue 0.1214 y el de zona de origen fue 0.1091.

**Respuesta 2 (TODO 3 y 4):** antes de correr, ¿qué esperas que pase con el PSI y con el MAE en la semana de feriado? ¿Y en la semana del aumento?

El feriado concentra viajes al aeropuerto y sube el PSI. En la simulación de peso 4 llegó a 0.1887 para distancia y 0.1964 para zona, con MAE de 0.9694 USD. El aumento del 20 % mantuvo ambos PSI por debajo de 0.08 y elevó el MAE a 4.1638 USD.

**Respuesta 3 (Paso 4):** en la semana de feriado con peso 8, el PSI es más de diez veces el de una semana normal. ¿Empeoró el modelo? ¿Por qué?

Con peso 8 el PSI de distancia fue 0.5422, frente a 0.0510 con peso 1. El MAE bajó de 1.1919 a 0.9440 USD. El muestreo puso más peso en trayectos para los que la regla de tarifa seguía siendo conocida.

**Respuesta 4 (Paso 5):** ¿qué umbral de PSI elegirías para la alerta, y con qué dos números de la tabla lo justificas?

Usaría 0.15. En las 200 semanas normales generó 0 alertas y detectó el 97.5 % de los feriados de peso 4. Con 0.20 la detección cae al 71.5 %.

**Lo que mostró la simulación:**

| Escenario | PSI de distancia | PSI de zona | MAE |
|---|---|---|---|
| Semanas normales (máximo de 200) | 0.1214 | 0.1091 | 1.3164 USD |
| Feriado, aeropuerto ×4 | 0.1887 | 0.1964 | 0.9694 USD |
| Aumento de 20% | 0.0767 | 0.0615 | 4.1638 USD |

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

NO SE REALIZO LA ACTIVIDAD EN CLASE

**Tu razonamiento:**

NO SE REALIZO LA ACTIVIDAD EN CLASE

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

NO SE REALIZO LA ACTIVIDAD EN CLASE

## Ejercicio 2: la alerta, en el servicio

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El servicio de la tarifa de la sesión pasada tiene ahora una ruta `/deriva`. [`deriva.py`](./starter/ejercicio2/deriva.py) trae `MonitorDeDeriva`: guarda los últimos 300 viajes que recibió el servicio y calcula el PSI de `distancia_km` y de `zona_origen` contra la referencia que guarda `entrenar.py` (`referencia_deriva.json`), con el umbral de 0.15. Los pasos 1 a 3 tienen `TODO` (las proporciones numéricas, las categóricas y el PSI); los pasos 4 (guardar solo los últimos viajes) y 5 (el estado, con la alerta) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`. Después:

```
python entrenar.py
python simular_semanas.py
```

[`simular_semanas.py`](./starter/ejercicio2/simular_semanas.py) manda al servicio una semana normal, una de feriado y una del aumento, y muestra `/deriva` después de cada una (no lo modifiques).

**Respuesta 1:** ¿qué dijo `/deriva` después de cada semana? ¿Alguna alerta te sorprendió, o te faltó?

Con 300 viajes por ventana, `/deriva` no alertó en la normal (PSI de distancia 0.0534 y de zona 0.0546) y sí en el feriado (0.2580 y 0.2211). En el aumento quedó apagada (0.0578 y 0.0477). La alerta refleja la mezcla de viajes que recibe el servicio.

**Respuesta 2:** la alerta del monitor no dijo nada en la semana del aumento, que es la que más empeora el modelo. ¿Qué alerta de la sesión pasada sí la habría visto, y por qué tarda más?

La alerta por MAE semanal habría visto el desajuste. Hay que esperar a que terminen los viajes, registrar el cobro y emparejarlo con la estimación correspondiente.

**Respuesta 3:** escribe la regla que usaría el equipo para decidir, con las dos alertas (la de deriva de este ejercicio y la del MAE de la sesión pasada), si lo que pasa es deriva de datos, deriva conceptual o nada. ¿Qué haría en cada caso?

Si sube el PSI y el MAE sigue estable, revisaría qué grupo cambió y mantendría el servicio mientras haya cobertura. Si sube el MAE con PSI estable, revisaría la regla de cobro y otras entradas. Si suben ambos, investigaría ambas causas. Si ambos quedan dentro de referencia, seguiría monitoreando.

**Si terminas antes:** el monitor mira solo dos features. Inventa una semana con deriva de datos que este monitor no vería. ¿Empeoraría el modelo?

Podrían pasar de viajes diurnos a nocturnos con las mismas distancias y zonas. Este monitor no mira la hora. El MAE podría subir si hay pocos viajes nocturnos en los datos de entrenamiento o el patrón nocturno cambió.

## Ejercicio 3: la deriva de tu proyecto

[Archivos del Ejercicio 3](desarrollo/ejercicio3/README.md)


La [simulación de deriva](desarrollo/ejercicio3/monitoreo/simular_deriva.py) escribe la [referencia de PSI](desarrollo/ejercicio3/monitoreo/referencia.json) y la [tabla de escenarios](desarrollo/ejercicio3/monitoreo/simulacion_deriva.csv). Para repetirla, desde la raíz de la solución ejecuta `python -m monitoreo.simular_deriva servicio/modelo.joblib monitoreo`. La API expone `/deriva` y se probó con una ventana fuera de la referencia. [Criterio y umbral](desarrollo/ejercicio3/docs/monitoreo.md#deriva)


Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el servicio instrumentado de la sesión pasada. Esta vez no hay plantilla.

### Entregable 1: la simulación, en `monitoreo/`

Un notebook o un script que, con tus datos de prueba:

- mida el PSI de al menos dos de tus features en ventanas normales (del tamaño de lo que recibe tu servicio en un período), para saber cuánto se mueve sin que nada cambie;
- simule una deriva de datos y una deriva conceptual que tengan sentido en tu problema, y mida el PSI y tu métrica de la Semana 11 en cada una;
- elija el umbral de la alerta con esos números, y guarde la referencia que necesita el servicio.

### Entregable 2: la alerta, en el servicio

Un monitor de deriva en tu servicio (puedes adaptar `deriva.py`) con una ruta que diga el PSI de la ventana actual y si hay alerta, y una prueba en `servicio/test_api.py` que compruebe que la alerta se enciende con una ventana alejada de la referencia.

### Entregable 3: `docs/monitoreo.md`

Agrega la sección **Deriva**: la tabla de la simulación, el umbral elegido y por qué, y qué deriva no detecta tu alerta.

**En tu proyecto, ¿qué deriva de datos es la más probable, y empeoraría tu modelo? ¿Y qué deriva conceptual?**

Una lista de fichajes que incluya más jugadores de 30 años o más cambia la distribución. En la simulación, el PSI de edad pasó de 0,0504 a 0,5881 y el recall subió de 35,3 % a 56,9 %. El costo pasó de 397 a 470 unidades por mil sobre una muestra con distinta composición. En la deriva conceptual inventada aumentan las caídas entre menores de 25 con las mismas entradas. El PSI queda igual y el recall baja a 16,8 %.

**Si tu alerta de deriva se enciende y tu métrica de desempeño no cambia, ¿qué haces?**

Revisaría qué edades, posiciones y fuentes cambiaron y esperaría a que maduren los resultados para medir el costo. En las 200 ventanas, el umbral de 0,0776 generó 10 alertas. Un aviso aislado amerita revisar las entradas; una decisión de ajuste requiere repetición del aviso o evidencia de desempeño.

## Antes de la próxima sesión

**Lectura:** ["How to Effectively Communicate Results to Stakeholders As a Data Scientist"](https://medium.com/@sahin.samia/how-to-effectively-communicate-results-to-stakeholders-as-a-data-scientist-711e88dd464f), Sahin Samia.

En las últimas cuatro sesiones construiste un servicio, un registro, métricas y alertas, con PSI, MAE, p95 y recall. ¿Qué cambia entre explicarle tu proyecto a otro científico de datos y a quien paga la factura? Escribe la primera oración que le dirías a cada uno.

Con el CSV que se usará en 14-02, al equipo de datos le diría «Entre las semanas del 2 y del 16 de noviembre, el MAE subió de 1,18 a 4,29 USD y el aumento se concentró en los viajes con taxímetro». A Operaciones le diría «En la semana del 16, el 47,1 % de los cobros superó en más de un 20 % lo que estimó la app». [Análisis y gráficos de 14-02](../semana-14-sesion-02/README.md#ejercicio-1-noviembre-para-dos-audiencias)

## Nota sobre el proyecto de laboratorio

Por el avance asíncrono de los laboratorios y del proyecto definitivo, este ejercicio usa la versión simplificada iniciada en 08-02.
