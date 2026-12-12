# Traslado de la integración continua

En el repositorio final, integra el contenido de esta carpeta de solución dentro de `psets/proyecto/`. Si ya hay un servicio u otro pipeline, mantén los archivos del laboratorio en una carpeta separada y actualiza la ruta de pruebas. Integra los pasos de [pruebas.yml](pruebas.yml) en el workflow existente o copia el archivo a `.github/workflows/pruebas-laboratorio.yml` en la raíz. Comprueba que las dependencias fijas y la ruta de pytest corresponden a los archivos trasladados.

Desde la raíz, el workflow usa Python 3.11 y corre:

```bash
python -m pip install -r psets/proyecto/requirements.txt
python -m pytest psets/proyecto -v
```

Las pruebas fabrican sus datos y su modelo de prueba. El código de salida 5 de pytest señala que no se ejecutó ninguna prueba y se conserva como fallo. Para la evidencia del laboratorio queda pendiente obtener, en una rama de prueba autorizada del repositorio final, una corrida con un valor esperado incorrecto y otra tras corregirlo. El README de 12-01 debe enlazar ambas corridas y el paso de pytest que mostró la aserción.
