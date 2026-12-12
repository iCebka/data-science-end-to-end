# Cuándo revisar, ajustar o retirar la estimación

Si retiramos el modelo, Fichajes vuelve a ordenar las revisiones con su proceso manual y por fecha de nueva valoración. Pierde la lista priorizada por riesgo y conserva el contexto de cada caso. El histórico de predicciones y la versión quedan disponibles para explicar el cambio.

| Acción | Condición | Riesgo y responsable |
|---|---|---|
| Revisar | PSI mayor que 0,0776 en dos ventanas completas, tasa de alertas que cambia más de 10 puntos entre meses comparables o un error de servidor en el lote | Datos verifica la alimentación y la mezcla de entradas. Informa a Fichajes si cambia la cobertura de la lista. |
| Ajustar | Tasa de omisión de un grupo más de 20 puntos por encima del total, con al menos 25 depreciaciones observadas del grupo en la revisión acumulada de cohortes maduras | Datos mide el efecto por edad y propone cambios de umbral, calibración o características. Fichajes revisa capacidad y consecuencias. |
| Retirar | Costo por mil igual o mayor que no alertar durante dos meses enteramente maduros consecutivos, con al menos 200 valoraciones etiquetadas en cada mes | Fichajes decide con Datos y avisa a quienes usan el lote. Dos períodos reducen la influencia de una sola ventana ruidosa y el mínimo evita decidir con pocos casos. |

La tasa de alertas pasó de 4,2 % a 23,7 % entre agosto y septiembre. Es una señal para revisar. Entre las depreciaciones maduras observadas, el modelo omitió el 82,8 % de las de menores de 30 (134 casos positivos) y el 20,7 % de las de jugadores de al menos 30 (87 positivos). El total omitido fue 58,4 %. El grupo joven cruza el umbral de ajuste. Estas diferencias describen la muestra y el umbral usados. Para saber qué parte surge de la edad y cuál de la liga, la cobertura histórica o la mezcla de valoraciones, hace falta una evaluación estratificada.

Febrero tuvo 253 unidades por mil frente a 239 sin alertas. Marzo fue mejor que su referencia. Julio mostraba 241 frente a 227 entre las 291 valoraciones maduras de las 300 observadas al corte. No se observan dos meses completos seguidos que cumplan la regla de retirada.

Para volver a producción, Datos comprueba que la versión candidata mejora el costo frente a la referencia en dos cohortes temporales maduras, supera las pruebas de API y reduce la brecha que motivó la retirada. Fichajes aprueba el cambio de alias y recibe la versión servida. El criterio puede tardar en detectar una caída dentro de una liga con pocos casos mientras se acumulan etiquetas.
