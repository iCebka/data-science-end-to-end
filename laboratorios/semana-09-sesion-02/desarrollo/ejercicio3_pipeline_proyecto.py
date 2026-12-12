"""Comprueba el pipeline del proyecto sobre la división temporal."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().with_name("plantilla-pipeline")))
from pipeline_proyecto import CORTE, ENTRADAS, OBJETIVO, SEPARACION, cargar_y_dividir, construir_preparacion


if __name__ == "__main__":
    camino = Path("features_proyecto.csv")
    ent, prueba = cargar_y_dividir(camino if camino.is_file() else None)
    prep = construir_preparacion()
    ent_lista = prep.fit_transform(ent[ENTRADAS])
    prueba_lista = prep.transform(prueba[ENTRADAS])
    print(f"Corte {CORTE.date()}, separación {SEPARACION.days} días")
    print("Entrenamiento:", ent_lista.shape)
    print("Prueba:", prueba_lista.shape)
    print("Clases en prueba:", prueba[OBJETIVO].value_counts().to_dict())
    print("Columnas:", prep.get_feature_names_out().tolist())
