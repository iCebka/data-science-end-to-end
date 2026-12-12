# Laboratorio de depreciación de futbolistas

La unidad del modelo es una valoración por jugador y fecha. El objetivo es detectar una caída del valor de mercado de al menos el 40 % a 12 meses, con una tolerancia de 65 días. La alerta propone revisar un expediente. Los datos de modelado proceden de la Semana 08-02 del laboratorio.

- [Despliegue, exportación y versionado](docs/despliegue.md)
- [Monitoreo y deriva](docs/monitoreo.md)
- [Criterio de retirada](docs/criterio_retirada.md)
- [Preparación de la integración continua](ci/README.md)

Desde esta carpeta, instala `requirements.txt` y ejecuta `python -m pytest -v`. Los ocho casos de prueba no requieren modelos entrenados ni CSV. Para entrenar al trasladar la solución, copia también 08-02 en la estructura `laboratorios/semana-08-sesion-02/` con `modelo_etiquetado.csv` y `verdad_depreciacion.csv.gz`. El CSV de modelado permite entrenar. El archivo de fechas permite reproducir el monitoreo con etiquetas maduras.
