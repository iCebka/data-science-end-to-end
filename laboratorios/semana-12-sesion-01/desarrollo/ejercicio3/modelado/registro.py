"""Guarda y verifica las corridas del laboratorio en MLflow."""
import hashlib
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn

from .modelos import MODELOS, evaluar, medir
from .pipeline_proyecto import CORTE, ENTRADAS, OBJETIVO, SEPARACION, cargar_y_dividir, ruta_datos

EXPERIMENTO = "depreciacion-futbolistas"


def huella(ruta):
    with Path(ruta).open("rb") as archivo:
        return hashlib.file_digest(archivo, "sha256").hexdigest()


def registrar_corridas(salida):
    ruta = ruta_datos()
    entrenamiento, prueba = cargar_y_dividir(ruta)
    mlflow.set_experiment(EXPERIMENTO)
    hash_datos = huella(ruta)
    filas = []
    for nombre in MODELOS:
        modelo, medida = evaluar(nombre, entrenamiento, prueba)
        with mlflow.start_run(run_name=nombre) as run:
            parametros = dict(
                fecha_corte=str(CORTE.date()), separacion_dias=SEPARACION.days,
                filas_entrenamiento=len(entrenamiento), filas_prueba=len(prueba),
                huella_datos_sha256=hash_datos, sklearn=sklearn.__version__,
            )
            parametros.update({k: str(v) for k, v in modelo.named_steps["modelo"].get_params().items()})
            mlflow.log_params(parametros)
            mlflow.log_metrics({k: v for k, v in medida.items() if k != "modelo"})
            mlflow.sklearn.log_model(modelo, "modelo", pip_requirements=[f"scikit-learn=={sklearn.__version__}",
                                                                        "pandas==2.2.2", "numpy==1.26.4"])
            filas.append(dict(medida, run_id=run.info.run_id))
        print(nombre, run.info.run_id, round(medida["balanced_acc_prueba"], 6), flush=True)
    tabla = pd.DataFrame(filas).sort_values("balanced_acc_prueba", ascending=False)
    mejor = tabla.iloc[0]
    cliente = mlflow.MlflowClient()
    cliente.set_tag(mejor.run_id, "candidato", "final")
    recuperado = mlflow.sklearn.load_model(f"runs:/{mejor.run_id}/modelo")
    balanceada = medir(prueba[OBJETIVO], recuperado.predict(prueba[ENTRADAS]))["balanced_acc"]
    assert np.isclose(balanceada, mejor.balanced_acc_prueba, rtol=0, atol=1e-12)
    corridas = mlflow.search_runs(experiment_names=[EXPERIMENTO])
    corridas = corridas[corridas.run_id.isin(tabla.run_id)].set_index("run_id").loc[tabla.run_id].reset_index()
    assert len(corridas) == 4 and corridas["tags.candidato"].eq("final").sum() == 1
    columnas = [
        "run_id", "tags.mlflow.runName", "tags.candidato", "params.fecha_corte",
        "params.separacion_dias", "params.huella_datos_sha256", "params.sklearn",
        "metrics.balanced_acc_entrenamiento", "metrics.balanced_acc_prueba",
        "metrics.f1_prueba", "metrics.precision_prueba", "metrics.recall_prueba", "metrics.segundos",
    ]
    corridas[columnas].to_csv(salida, index=False)
    print("Balanced accuracy recuperada:", balanceada)
    return corridas[columnas]
