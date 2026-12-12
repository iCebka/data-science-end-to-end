"""Entrena los tres modelos iniciales con el pipeline compartido."""
from pathlib import Path
import sys

import pandas as pd

for padre in Path(__file__).resolve().parents:
    proyecto = padre / "semana-12-sesion-01/desarrollo/ejercicio3"
    if proyecto.is_dir():
        sys.path.insert(0, str(proyecto))
        break

from modelado.modelos import MODELOS, evaluar
from modelado.pipeline_proyecto import cargar_y_dividir


if __name__ == "__main__":
    origen = Path("features_proyecto.csv")
    ent, prueba = cargar_y_dividir(origen if origen.is_file() else None)
    tabla = pd.DataFrame([evaluar(nombre, ent, prueba)[1] for nombre in MODELOS[:3]])
    salida = Path("output/ejercicio3")
    salida.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(salida / "resultados_proyecto.csv", index=False, float_format="%.6f")
    print(tabla.round(4).to_string(index=False))
