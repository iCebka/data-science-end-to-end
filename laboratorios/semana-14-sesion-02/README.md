# Semana 14, Sesión 2: Comunicación técnica y ejecutiva de los resultados

> Objetivo de la sesión: adaptar la presentación de los resultados y limitaciones de tu proyecto a una audiencia técnica y a una audiencia ejecutiva.

**Lectura previa de esta sesión:** ["How to Effectively Communicate Results to Stakeholders As a Data Scientist"](https://medium.com/@sahin.samia/how-to-effectively-communicate-results-to-stakeholders-as-a-data-scientist-711e88dd464f), Sahin Samia.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 11: The Human Side of Machine Learning.

## Requisitos antes de esta sesión

**Solución.** Instalar [las dependencias](./desarrollo/requirements.txt) con Python 3.12. Ejecutar `python graficos_tarifa.py` en `desarrollo/ejercicio1/`. En `desarrollo/ejercicio2/`, ejecutar `python comprobar.py` y `python costos_fraude.py`. Desde `desarrollo/`, `docker compose run --build --rm ejercicio1` guarda los dos gráficos en `output/ejercicio1/`.

Nada nuevo que instalar. Hoy se escribe más de lo que se programa: los dos scripts preparan los números y los gráficos, y el trabajo es decidir qué se dice a quién.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué hay que saber de la audiencia antes de preparar la presentación? ¿Qué recomienda hacer con la jerga técnica?**

Primero hay que saber qué decisión toma la audiencia y qué nivel técnico tiene. Al equipo de datos le sirve el método. A la gerencia le sirven el costo y el tiempo para actuar. Explicaría los términos técnicos que sean imprescindibles.

**¿Qué lugar le da el artículo a las limitaciones y a la incertidumbre de los resultados?**

El artículo recomienda decir qué supuestos se usaron, qué cubren los datos y cuánta confianza merece la conclusión. Así la audiencia puede evaluar si el resultado alcanza para decidir.

## Pregunta de apertura

¿Qué cambia entre explicarle tu proyecto a otro científico de datos y a quien paga la factura? Escribe la primera oración que le dirías a cada uno.

«A partir del 16 de noviembre, el MAE semanal de la tarifa pasó de 1.18 a 4.29 USD y el cambio se concentró en viajes con taxímetro».

«Desde el 16 de noviembre, casi la mitad de los pasajeros pagó más de un 20 % por encima de la estimación».

## Ejercicio 1: noviembre, para dos audiencias

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`tarifas_noviembre.csv`](./starter/ejercicio1/tarifas_noviembre.csv) tiene los 1156 viajes de noviembre del monitoreo de la Semana 13: la tarifa estimada por la versión 1, la cobrada y si el viaje tenía tarifa fija. [`graficos_tarifa.py`](./starter/ejercicio1/graficos_tarifa.py) calcula el resumen por semana y dibuja dos gráficos con los mismos datos, `grafico_tecnico.png` y `grafico_ejecutivo.png`. Los 3 `TODO`: el resumen, el gráfico técnico y el gráfico ejecutivo.

Las diapositivas usan las estimaciones del CSV provisto. Las cifras de la nueva ejecución de 13-02 están en su propio README. [Semana 13-02](../semana-13-sesion-02/README.md#ejercicio-1-la-tarifa-instrumentada)

```
python graficos_tarifa.py
```

**Respuesta 1 (TODO 1):** el MAE pasó de 1.18 a 4.29. Antes de calcularlo: ¿qué número de la tabla le dirías a la gerente de operaciones, que nunca oyó hablar del MAE?

Le diría cuántos pasajeros pagaron más de un 20 % sobre lo estimado. Pasamos de 2.7 % en la semana del 2 a 47.1 % en la del 16.

**Respuesta 2 (TODO 2 y 3):** los dos gráficos usan los mismos viajes. Haz una lista de todo lo que cambia entre uno y otro: la métrica, el título, la cantidad de series, los colores.

- El gráfico técnico muestra el MAE en dólares, con dos series (taxímetro y tarifa fija), una leyenda y una línea de referencia en 1.17 USD.
- El ejecutivo muestra el porcentaje de viajes con cobro más de un 20 % por encima de la estimación. Lleva una barra por semana, destaca las dos últimas con otro color y pone el porcentaje sobre cada barra.

**Respuesta 3:** escribe las dos diapositivas. Cada una tiene un título que es una oración completa, el gráfico y como máximo cuatro líneas.

**Diapositiva técnica** (para el equipo de datos):

**El error de la tarifa aumentó desde el 16 de noviembre en los viajes con taxímetro.**

![MAE semanal por tipo de tarifa](./desarrollo/ejercicio1/grafico_tecnico.png)

Comparamos tarifa estimada y cobrada en 1 156 viajes, agrupados por semana y tipo de tarifa. El MAE agregado subió de 1.18 a 4.29 USD. El conjunto cubre solo cuatro semanas de noviembre.

**Diapositiva ejecutiva** (para la gerente de operaciones):

**En la semana del 16, casi la mitad de los cobros superó en más del 20 % la tarifa estimada.**

![Semanas en que el cobro superó en más de 20 % la estimación](./desarrollo/ejercicio1/grafico_ejecutivo.png)

En la semana del 16, el 47.1 % pagó más de un 20 % por encima de la estimación y el cobro medio superó la estimación en 4.23 USD. Pido a Operaciones confirmar la tarifa vigente para actualizar las estimaciones de taxímetro.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

NO SE REALIZO LA ACTIVIDAD EN CLASE

**Tu razonamiento:**

NO SE REALIZO LA ACTIVIDAD EN CLASE

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

NO SE REALIZO LA ACTIVIDAD EN CLASE

## Ejercicio 2: el fraude, en dólares

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El reporte técnico de la Semana 13 decía que el recall de la semana del 16 cayó de 0.74 a 0.28. [`costos_fraude.py`](./starter/ejercicio2/costos_fraude.py) lo traduce a dólares con los costos de la Semana 11 (40 por fraude no detectado, 3 por revisar un pago legítimo). Los pasos 1 a 3 tienen `TODO`: los errores por semana, su costo y el costo de una semana normal. Los pasos 4 (la oración para la gerencia) y 5 (lo que cuesta un mes así) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python costos_fraude.py`.

**Respuesta 1:** ¿qué oración te dio el paso 4? ¿Qué le falta para que la gerente pueda decidir algo?

«La semana del 16 de noviembre, el fraude que no detectamos y las revisiones costaron 2 359 dólares, 2.7 veces una semana normal». Para decidir faltan la recomendación, quién tendría que ejecutarla y el supuesto del cálculo.

**Respuesta 2:** escribe el mensaje ejecutivo completo, en cinco oraciones como máximo: qué pasó, cuánto cuesta, qué recomiendan, qué necesitan y qué riesgo queda.

La semana del 16, el fraude perdido y las revisiones costaron 2 359 USD, frente a 867 USD en una semana habitual. Si se repite cuatro semanas, el exceso estimado es de 5 968 USD. Pido autorización para revisar los pagos omitidos y probar un umbral con el equipo de fraude. Hasta que maduren los contracargos recientes, desconocemos si la caída sigue.

**Respuesta 3:** el costo de 40 dólares por fraude no detectado es una suposición de la Semana 11. ¿Dónde lo dirías, en el mensaje ejecutivo o en el técnico? ¿Qué pasa con tu recomendación si el costo real fuera la mitad?

Mencionaría los 40 USD en el mensaje ejecutivo con una frase y dejaría el cálculo en el informe técnico. Si el fraude omitido costara 20 USD, la semana del 16 costaría 1 259 USD frente a una semana habitual de 507 USD. Seguiría investigando, pero estimaría 3 008 USD adicionales en cuatro semanas.

## Ejercicio 3: los resultados de tu proyecto, dos veces

[Archivos del Ejercicio 3](desarrollo/ejercicio3/README.md)


Las dos diapositivas se entregan en PDF. Se regeneran con el [script de documentos](desarrollo/ejercicio3/docs/generar_diapos.py), la [tabla de validación](../semana-11-sesion-02/desarrollo/ejercicio3/prueba_final.csv) y las dependencias de [generación de PDF](desarrollo/ejercicio3/docs/requirements.txt).

- [Diapositiva técnica](desarrollo/ejercicio3/docs/resultados_tecnico.pdf)
- [Diapositiva ejecutiva](desarrollo/ejercicio3/docs/resultados_ejecutivo.pdf)


Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md). Esta vez no hay plantilla.

### Entregable 1: `docs/resultados_tecnico.pdf`

Una diapositiva para otra persona del equipo de datos: el modelo y la línea base, la métrica de la Semana 11 con su esquema de validación, lo que mostró el monitoreo y las limitaciones, con los números.

### Entregable 2: `docs/resultados_ejecutivo.pdf`

La misma diapositiva para quien decide si se usa el modelo: un título que dice la conclusión, el resultado en la unidad de quien decide (dinero, tiempo, casos), qué recomiendan, qué necesitan y qué no hace el modelo. Sin el nombre del algoritmo ni de la métrica.

Puedes armar las dos diapositivas en lo que prefieras (Google Slides, PowerPoint, Markdown exportado) y guardarlas en PDF.

**¿Qué número de tu proyecto usaste en la versión ejecutiva que no aparece en la técnica? ¿De dónde salió?**

La versión ejecutiva dice que se omitieron 61 de cada 100 caídas. Sale del complemento del recall de 38,9 % en la prueba final. Así se puede decidir cuánto riesgo tolerar al reducir la carga de revisión.

**¿Qué limitación dejaste en las dos versiones, y cómo la dijiste en cada una?**

Ambas indican que confirmar una caída puede demorar unos 14 meses. En la técnica se relaciona con la ventana de etiquetado y con el caso de deriva conceptual. En la ejecutiva se explica cuánto tardaría Fichajes en saber si el piloto detecta las caídas.

## Antes de la próxima sesión

**Lectura:** ["AI Model Lifecycle Management: From Development to Decommissioning"](https://blog.cognitiveview.com/ai-model-lifecycle-management-from-development-to-decommissioning/), CognitiveView. [Guía complementaria sobre retirada de sistemas](https://airc.nist.gov/airmf-resources/playbook/manage/), NIST.

Hoy escribiste "qué no hace el modelo" en una diapositiva. Ahora imagina que sí lo hace mal: ¿bajo qué condición apagarías el modelo de tu proyecto, y quién tendría que enterarse?

Retiraría la lista automática de depreciación si durante dos meses consecutivos con etiquetas maduras su costo por mil iguala o supera el de no emitir alertas. Pediría al menos 200 valoraciones etiquetadas en cada mes. El equipo de Datos comprobaría la condición y avisaría a Fichajes para que decida y vuelva a priorizar las revisiones con su proceso manual. [Criterio de retirada de 15-01](../semana-15-sesion-01/desarrollo/ejercicio3/docs/criterio_retirada.md)

## Nota sobre el proyecto de laboratorio

Por el avance asíncrono de los laboratorios y del proyecto definitivo, este ejercicio usa la versión simplificada iniciada en 08-02.
