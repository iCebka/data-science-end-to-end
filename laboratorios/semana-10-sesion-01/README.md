# Semana 10, Sesión 1: Entrenamiento y comparación de modelos I: línea base y ensamblajes

> Objetivo de la sesión: entrenar un modelo de línea base y un modelo de ensamblaje sobre los datos preparados de tu proyecto, y aplicar regularización cuando el modelo se sobreajusta, sin derivar la matemática del descenso de gradiente.

**Lectura previa de esta sesión:** ["Ensembles in Machine Learning"](https://medium.com/data-science/ensembles-in-machine-learning-9128215629d1), Towards Data Science.

**Referencia de esta sesión:** [Ensemble methods (documentación oficial de scikit-learn)](https://scikit-learn.org/stable/modules/ensemble.html).

## Requisitos antes de esta sesión

**Solución.** Instalar [las dependencias](./desarrollo/requirements.txt) con Python 3.12. Abrir [línea base y ensamblaje](./desarrollo/ejercicio1_linea_base_y_ensamblaje.ipynb) y [regularización](./desarrollo/ejercicio2_regularizacion.ipynb) desde `desarrollo/`. Para reconstruir y ejecutar los scripts en contenedores, usar `docker compose run --build --rm ejercicio1` o `ejercicio2` desde `desarrollo/`. Los CSV de resultados quedan en `desarrollo/output/`.

Nada nuevo que instalar: todo lo de hoy está en scikit-learn, que ya usaste la sesión pasada. Ten a mano el script `pipeline_proyecto.py` de tu proyecto, de la Semana 9, Sesión 2.

Los laboratorios de hoy son notebooks: entrenar y comparar modelos es experimentar, y en un notebook vuelves a correr solo el modelo que cambiaste, sin reentrenar los demás. La preparación no se copia en el notebook: se importa del script, para que todos los modelos usen exactamente la misma.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es un ensamblaje, y en qué se diferencian bagging y boosting en la forma de combinar sus modelos?**

Un ensamblaje es una técnica que combina las predicciones de varios modelos para obtener un resultado más preciso y estable. En bagging, los modelos se entrenan de forma independiente sobre distintas muestras aleatorias de los datos y sus predicciones se combinan mediante promedios o votaciones. En boosting, los modelos se entrenan secuencialmente, de manera que cada nuevo modelo intenta corregir los errores acumulados de los anteriores. 
Medium

**¿Por qué un promedio de muchos árboles puede equivocarse menos que el mejor de esos árboles por separado?**

Porque los árboles pueden cometer errores diferentes y, al promediar sus predicciones, algunos de esos errores se compensan. Esto reduce la varianza y hace que el resultado sea menos sensible a las particularidades de los datos de entrenamiento. La mejora depende de que los árboles tengan suficiente diversidad y sus errores no estén demasiado correlacionados.

## Pregunta de apertura

**Ya tienes los datos listos para entrenar. Si entrenas dos modelos sobre el mismo conjunto y uno da un error mucho menor en entrenamiento que en prueba, ¿qué le está pasando?**

El modelo probablemente está sufriendo sobreajuste (overfitting). Esto significa que se ha ajustado demasiado a los datos de entrenamiento, aprendiendo incluso patrones particulares o ruido que no se generalizan a datos nuevos. Por eso obtiene un error bajo en entrenamiento, pero su rendimiento empeora al evaluarlo con datos de prueba.

## Ejercicio 1: línea base, un árbol y un bosque

Notebook: [`starter/ejercicio1_linea_base_y_ensamblaje.ipynb`](./starter/ejercicio1_linea_base_y_ensamblaje.ipynb), sobre [`starter/viajes_features.csv`](./starter/viajes_features.csv), el mismo de la sesión pasada. La preparación de la Semana 9 está en [`starter/preparacion_taxis.py`](./starter/preparacion_taxis.py) y el notebook la importa. Ya trae una función `evaluar` que entrena cada modelo, mide el error absoluto medio en entrenamiento y en prueba, y lo registra en una tabla. Los 4 `TODO` son los modelos, cada uno en su celda. Córrelo completo una vez antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1):** la línea base predice siempre la mediana de la tarifa. ¿Cuánto esperas que se equivoque en promedio? ¿Para qué sirve un modelo que no usa ninguna columna?

Espero que la línea base tenga un error relativamente alto, porque siempre predice la mediana de las tarifas sin considerar las características de cada viaje. Sirve como punto de referencia para comprobar si los modelos más complejos realmente mejoran las predicciones. No podemos conocer el MAE exacto antes de ejecutarlo.

**Respuesta 2 (TODO 2):** un árbol sin límite puede seguir partiendo los datos hasta dejar un viaje por hoja. ¿Qué error esperas en entrenamiento, y qué esperas en prueba?

Espero que el árbol sin límite tenga un error de entrenamiento cercano a cero, porque puede ajustarse a casi todos los viajes individualmente. Sin embargo, en prueba espero un error considerablemente mayor, ya que puede memorizar particularidades de los datos de entrenamiento y sobreajustarse.

**Respuesta 3 (TODO 3 y 4):** ¿qué esperas que pase con la brecha entre entrenamiento y prueba al limitar la profundidad? ¿Y con 200 árboles promediados?

Al limitar la profundidad del árbol a 8, espero que aumente un poco el error de entrenamiento, pero que disminuya el error de prueba y se reduzca la brecha entre ambos. Con un bosque de 200 árboles, espero obtener predicciones más estables y un menor error de prueba, porque promediar varios árboles ayuda a reducir la varianza y el sobreajuste, aunque no necesariamente elimina la brecha.

**Lo que confirmó la tabla, TODO por TODO:**

| Modelo | MAE entrenamiento (USD) | MAE prueba (USD) | Brecha (USD) |
|---|---:|---:|---:|
| Línea base | 13.1998 | 12.5308 | −0.6690 |
| Árbol sin límite | 0.0029 | 1.7017 | 1.6988 |
| Árbol, profundidad 8 | 1.0098 | 1.2728 | 0.2630 |
| Bosque aleatorio | 0.4739 | 1.3016 | 0.8276 |

El árbol sin límite casi memoriza el entrenamiento. Al limitar la profundidad a 8, su error de prueba bajó a 1.2728 USD y quedó por debajo del bosque.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

NO SE REALIZO LA ACTIVIDAD EN CLASE

**Tu razonamiento:**

NO SE REALIZO LA ACTIVIDAD EN CLASE

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

NO SE REALIZO LA ACTIVIDAD EN CLASE

## Ejercicio 2: regularizar una regresión que se sobreajusta

Solo o en pareja. Notebook: [`starter/ejercicio2_regularizacion.ipynb`](./starter/ejercicio2_regularizacion.ipynb), sobre el mismo `viajes_features.csv` y con la misma preparación importada. Mismo esqueleto del Ejercicio 1; `evaluar` acepta además `grado_interacciones=3`, que agrega como columnas todos los productos entre columnas hasta grado 3. Los pasos 1 a 3 tienen `TODO`; los pasos 4 y 5 solo tienen la comprobación. Complétalos hasta que todas digan `OK`.

| Modelo | MAE entrenamiento (USD) | MAE prueba (USD) |
|---|---:|---:|
| Línea base | 13.1998 | 12.5308 |
| Lineal grado 3 | 0.9127 | 2.438 × 10⁹ |
| Ridge grado 3 | 1.0272 | 1.3209 |
| Gradient boosting | 1.0705 | 1.2754 |

Los cinco pasos dieron `OK` con scikit-learn 1.5.2 y SciPy 1.13.1.

**Respuesta 1:** ¿cuántas columnas recibe la regresión con interacciones de grado 3, y cuántas filas de entrenamiento hay? ¿Qué tiene que ver esa comparación con el error en prueba que obtuviste?

La regresión usa 3 275 columnas y 2 380 filas de entrenamiento. Algunas columnas son redundantes y el ajuste sin penalización se vuelve numéricamente inestable. Quedó un error de entrenamiento bajo y un error de prueba del orden de miles de millones. La magnitud exacta depende del solucionador.

**Respuesta 2:** ¿qué cambió entre `lineal grado 3` y `ridge grado 3` en el error de entrenamiento, y qué cambió en el de prueba? ¿Por qué Ridge empeora un poco en entrenamiento?

Ridge subió de 0.9127 a 1.0272 USD en entrenamiento y bajó a 1.3209 USD en prueba. Penalizar coeficientes grandes estabilizó el ajuste, a costa de un error ligeramente mayor sobre los datos de entrenamiento.

**Respuesta 3:** ¿qué modelo quedó mejor en prueba? ¿Cuánto mejor que la línea base?

Gradient boosting, con 1.2754 USD de MAE. La línea base obtuvo 12.5308 USD, una diferencia de 11.2554 USD por viaje.

**Si terminas antes:** la brecha de la línea base es negativa (se equivoca menos en prueba que en entrenamiento). ¿Cómo puede pasar eso con un modelo que no aprende nada?

La mediana aprendida se usa en los dos conjuntos. En esta división, las tarifas de prueba quedaron un poco más cerca de esa mediana.

## Ejercicio 3: los primeros modelos de tu proyecto

[Archivos del Ejercicio 3](desarrollo/ejercicio3/README.md)


### Entregable 1: `modelos_proyecto.py`

El [notebook resuelto](desarrollo/modelos_proyecto.ipynb) y el [script](desarrollo/ejercicio3_modelos_proyecto.py) importan la preparación del proyecto. Instala las [dependencias del proyecto](../semana-12-sesion-01/desarrollo/ejercicio3/requirements.txt) y ejecuta desde `desarrollo/`.

### Entregable 2: `resultados_proyecto.csv`

| Modelo | Balanced accuracy de entrenamiento | Balanced accuracy de prueba |
|---|---:|---:|
| Clase mayoritaria | 0,5000 | 0,5000 |
| Regresión logística | 0,6861 | 0,6793 |
| Gradient boosting | 0,7069 | 0,6985 |

[Tabla exportada](desarrollo/output/ejercicio3/resultados_proyecto.csv)

### Entregable 3: respuestas

**¿Cuál es tu línea base y por qué?** Predecir siempre la clase mayoritaria mide qué aporta un modelo que usa las características del jugador. En prueba obtiene 0,5000 de balanced accuracy y no detecta depreciaciones.

**¿Algún modelo se sobreajusta?** El ensamblaje pierde 0,0084 entre entrenamiento y prueba, frente a 0,0068 de la logística. Es una brecha pequeña en este corte. La sesión 11 comprueba si el resultado se sostiene en otros períodos.

**¿Qué regularización aplicaste?** La logística usa L2 con `C=1`. Al quitar L2 y conservar la misma división, obtuvimos 0,679313 de balanced accuracy en prueba frente a 0,679289 con L2. La diferencia es menor a 0,00003. El ensamblaje limita cada árbol a 15 hojas y usa una penalización de 1. [Comparación de la logística con y sin L2](desarrollo/output/ejercicio3/regularizacion_proyecto.csv)

**¿Cuánto mejora el mejor modelo?** El ensamblaje mejora 19,85 puntos porcentuales de balanced accuracy sobre la línea base.

## Antes de la próxima sesión

**Lectura:** ["Machine Learning vs LLM: Differences, Applications & Impact"](https://www.neuralconcept.com/post/ml-vs-llm-key-differences-applications-engineering-impact), Neural Concept.

Para estimar la tarifa de un viaje, podrías entrenar un ensamblaje, entrenar una red neuronal o escribirle a un LLM los datos del viaje y pedirle un número. ¿Qué tendrías que medir de cada opción, además del error, para decidir cuál usar en la app de taxis?

Además del error, mediría el tiempo de entrenamiento y de respuesta, el costo computacional y económico, y los recursos que necesita cada alternativa. También consideraría qué tan fácil es explicar sus predicciones, mantener el modelo y actualizarlo con nuevos datos.

Para una app de taxis es importante obtener estimaciones rápidas, consistentes y económicas. Por eso, si un ensamblaje ofrece un error similar al de una red neuronal o un LLM, pero necesita menos recursos y responde más rápido, probablemente sería la opción más conveniente.

## Nota sobre el proyecto de laboratorio

Por el avance asíncrono de los laboratorios y del proyecto definitivo, este ejercicio usa la versión simplificada iniciada en 08-02.
