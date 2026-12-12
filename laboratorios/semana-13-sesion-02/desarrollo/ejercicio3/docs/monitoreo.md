# Monitoreo de la estimación de depreciación

| Métrica | Tipo | Fuente y disponibilidad | Regla inicial |
|---|---|---|---|
| Peticiones, errores 422 y errores de servidor | Sistema | Middleware por predicción, inmediata | Revisar cualquier error de servidor en el lote. Si aumenta el 422, revisar el contrato de entrada. |
| Latencia p50 y p95 | Sistema | Middleware, última ventana de hasta 10 000 peticiones | Revisar latencia p95 mayor que 200 ms durante dos lotes. Es un presupuesto de la demo, independiente del plazo de 24 horas de entrega del lote. |
| Tasa de alertas y puntuación mediana | Modelo sin etiqueta | Registro de predicciones por mes y versión | Revisar si cambia más de 10 puntos porcentuales la tasa respecto del mes anterior con una muestra comparable. |
| Costo por mil, recall y tasa de omisión por edad | Modelo con etiqueta | Registro unido a la valoración futura por jugador y fecha, cuando cierran los 12 meses más 65 días y hay fecha futura observada | Comparar el costo con no emitir alertas. Aplicar el mínimo de casos y el criterio de retirada. |

La repetición de 13-02 envió 2 304 valoraciones de febrero a septiembre de 2023. En el corte simulado del 30 de septiembre de 2024, agosto y septiembre aún no tenían etiquetas maduras. Sus tasas de alerta fueron 4,2 % y 23,7 %. Ese salto describe lo que el servicio marcó para revisión. La exactitud se mide cuando la ventana de la etiqueta permite juzgar el resultado y hay valoración futura observada. El archivo `verdad_depreciacion.csv.gz` de 08-02 aporta esa fecha.

## Deriva

Se compararon 200 ventanas de prueba de 300 entradas con la referencia de entrenamiento. El umbral de 0,0776 es el percentil 95 del mayor PSI de edad o posición, con 10 señales en las 200 ventanas de la muestra de referencia de la simulación. La hoja de casos muestra dos cambios ilustrativos.

| Caso | PSI de edad | PSI de posición | Alerta | Recall | Costo por mil |
|---|---:|---:|---|---:|---:|
| Normal | 0,0504 | 0,0075 | Apagada | 35,3 % | 397 |
| Mayor proporción de jugadores de al menos 30 años | 0,5881 | 0,0556 | Encendida | 56,9 % | 470 |
| Más depreciaciones entre menores de 25, con las mismas entradas | 0,0504 | 0,0075 | Apagada | 16,8 % | 957 |

La deriva conceptual es simulada. Cambia el resultado de algunos casos jóvenes sin mover sus edades ni posiciones. Un PSI estable deja pasar ese escenario. El costo y el recall con etiquetas maduras permiten detectarlo. Si el PSI sube con costo estable se revisa primero la mezcla de casos, la calidad de las fuentes y la cobertura de grupos. [Datos de la simulación](../monitoreo/simulacion_deriva.csv)
