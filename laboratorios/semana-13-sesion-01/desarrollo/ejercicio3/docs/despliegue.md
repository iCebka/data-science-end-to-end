# Despliegue de la estimación de depreciación

El equipo de fichajes recibe una lista de valoraciones para revisar. Proponemos calcularla cada noche, con un plazo de hasta 24 horas desde la nueva valoración. Los casos son las nuevas combinaciones jugador-fecha del archivo de entrada. Hay 90 018 casos en la prueba histórica y 2 304 en la repetición de monitoreo. Son tamaños de nuestras simulaciones. Para producción habría que medir cuántas valoraciones llegan al día.

El archivo de entrada incluye la valoración en euros, los datos del jugador y los agregados históricos disponibles en esa fecha. La API calcula las dos características binarias con la misma función que usó el entrenamiento. Una decisión inmediatamente después de registrar una valoración necesitaría integrar el servicio en línea con la fuente. El lote deja ese caso para la siguiente ventana, que es admisible en el escenario de revisión diaria.

## Cómo correr el servicio

Desde la raíz de esta solución, crea un entorno de Python con `requirements.txt` y un registro nuevo. Los ejemplos usan un registro SQLite local. El comando para 12-02 exporta la corrida marcada como final en el notebook de 11-01. Usa el identificador de **tu** registro y el umbral validado de 0.70.

```bash
export MLFLOW_TRACKING_URI=sqlite:///registro_depreciacion.db
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -c 'from modelado.registro import registrar_corridas; registrar_corridas("corridas_proyecto.csv")'
python -m servicio.registro exportar --run-id ID_DE_TU_CORRIDA --umbral 0.70
docker compose up --build -d
curl --fail http://127.0.0.1:8085/salud
curl --fail -H 'Content-Type: application/json' --data @servicio/ejemplo.json http://127.0.0.1:8085/predecir
docker compose down
```

También puede arrancarse con `uvicorn servicio.api:app --port 8085` en la misma carpeta. El artefacto exportado es regenerable. Contiene el pipeline, el umbral y su identificador de versión. Compose conserva las predicciones en `output/predicciones.jsonl`.

## Versionado y registro

En 13-01, sobre un registro nuevo para las versiones, se registran los dos modelos y se promueve la versión de menor costo en la validación temporal. Los comandos registran primero el ensamblaje y luego la red neuronal.

```bash
export MLFLOW_TRACKING_URI=sqlite:///versiones_depreciacion.db
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m servicio.registro registrar --umbral 0.70
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m servicio.registro registrar --modelo 'red neuronal' --umbral 0.65
python -m servicio.registro promover 1
python -m servicio.registro exportar
docker compose up --build -d
```

En la validación temporal fuera de muestra, la versión 1 estimó 346,9 unidades por mil y la versión 2, 371,9. Sobre la prueba final, fueron 337,1 y 342,5. El equipo de datos propone el cambio y Fichajes revisa sus efectos sobre la carga de revisión y las omisiones por grupo. La versión aprobada queda en el alias `produccion`. Para volver a una versión anterior se mueve el alias a su número, se repite la exportación y se reconstruye el servicio. En un registro que ya tenga versiones, consulta sus números antes de promover.
