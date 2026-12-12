from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

# La misma tabla preparada en la Semana 8.
ruta = Path("modelo_etiquetado.csv")
if not ruta.is_file():
    carpeta = Path(__file__).resolve().parent
    if carpeta.name == "ejercicio3":
        carpeta = carpeta.parent
    ruta = carpeta.parents[1] / (
        "semana-08-sesion-02/desarrollo/plantilla-eda/output/modelo_etiquetado.csv"
    )
datos = pd.read_csv(ruta)

# La columna que nuestro modelo va a predecir.
OBJETIVO = "TARGET_DEPRECIACION_40"

# Feature 1: jugador con al menos 30 años.
datos["ES_MAYOR_30"] = (datos["EDAD_ANIOS"] >= 30).astype(int)

# Feature 2: depreciacion previa de al menos el 20%.
datos["CAIDA_PREVIA_20"] = (
    datos["VARIACION_PREVIA_12M_PCT"] <= -20
).astype("Int64")

# Mantener los valores faltantes cuando no existe una valoracion previa.
datos.loc[
    datos["VARIACION_PREVIA_12M_PCT"].isna(),
    "CAIDA_PREVIA_20"
] = pd.NA

# Evidencia: comparar la depreciacion futura por grupos.
print("Depreciacion segun edad:")
print(
    datos.groupby("ES_MAYOR_30")[OBJETIVO]
    .agg(["count", "mean"])
    .round(3)
)

print("\nDepreciacion segun caida previa:")
print(
    datos.groupby("CAIDA_PREVIA_20", dropna=False)[OBJETIVO]
    .agg(["count", "mean"])
    .round(3)
)

print("\nPrimeras filas:")
print(datos.head())



# Guardar el dataset con las dos columnas nuevas.
salida = Path("output/ejercicio3/features_proyecto.csv")
salida.parent.mkdir(parents=True, exist_ok=True)
with NamedTemporaryFile(dir=salida.parent, delete=False) as archivo:
    temporal = Path(archivo.name)
try:
    datos.to_csv(temporal, index=False)
    temporal.chmod(0o644)
    temporal.replace(salida)
finally:
    temporal.unlink(missing_ok=True)
