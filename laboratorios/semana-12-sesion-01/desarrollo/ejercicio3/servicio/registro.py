"""Registra modelos del ejercicio y exporta una instantánea para el servicio."""
import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import mlflow
import mlflow.sklearn

from modelado.modelos import entrenar, medir
from modelado.pipeline_proyecto import OBJETIVO, ENTRADAS, cargar_y_dividir
from modelado.validacion import errores

NOMBRE = "depreciacion-futbolistas"
ALIAS = "produccion"
RUTA = Path(__file__).with_name("modelo.joblib")


def registrar(nombre, umbral, hojas):
    opciones = {"max_leaf_nodes": hojas} if nombre == "gradient boosting" else {}
    entrenamiento, prueba = cargar_y_dividir()
    modelo, segundos = entrenar(nombre, entrenamiento, **opciones)
    pred = modelo.predict_proba(prueba[ENTRADAS])[:, 1] >= umbral
    mlflow.set_experiment(f"{NOMBRE}-versiones")
    with mlflow.start_run(run_name=nombre):
        mlflow.log_params(dict(modelo=nombre, umbral=umbral, **opciones))
        mlflow.log_metrics(dict(segundos=segundos, **medir(prueba[OBJETIVO], pred), **errores(prueba[OBJETIVO], pred)))
        info = mlflow.sklearn.log_model(modelo, "modelo", registered_model_name=NOMBRE)
    cliente = mlflow.MlflowClient()
    version = next(v for v in cliente.search_model_versions(f"name='{NOMBRE}'") if v.run_id == info.run_id)
    cliente.set_model_version_tag(NOMBRE, version.version, "umbral", str(umbral))
    print(f"Versión {version.version}, corrida {info.run_id}, umbral {umbral:.2f}")
    return version


def promover(version):
    cliente = mlflow.MlflowClient()
    cliente.set_registered_model_alias(NOMBRE, ALIAS, str(version))
    print(f"{ALIAS} apunta a {version}")


def exportar(run_id=None, umbral=None, destino=RUTA):
    if run_id:
        version = run_id
        uri = f"runs:/{run_id}/modelo"
        if umbral is None:
            raise ValueError("Indica el umbral validado cuando exportes por run_id.")
    else:
        registrada = mlflow.MlflowClient().get_model_version_by_alias(NOMBRE, ALIAS)
        version = registrada.version
        uri = f"models:/{NOMBRE}/{version}"
        umbral = float(registrada.tags["umbral"])
    artefacto = dict(modelo=mlflow.sklearn.load_model(uri), version=str(version), umbral=umbral)
    destino = Path(destino)
    with NamedTemporaryFile(dir=destino.parent, delete=False) as temporal:
        ruta_temporal = Path(temporal.name)
    try:
        joblib.dump(artefacto, ruta_temporal)
        os.replace(ruta_temporal, destino)
    finally:
        ruta_temporal.unlink(missing_ok=True)
    print(f"Exportada versión {version} con umbral {umbral:.2f} en {destino}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    acciones = parser.add_subparsers(dest="accion", required=True)
    alta = acciones.add_parser("registrar")
    alta.add_argument("--modelo", choices=("gradient boosting", "red neuronal"), default="gradient boosting")
    alta.add_argument("--umbral", type=float, required=True)
    alta.add_argument("--hojas", type=int, default=15)
    alias = acciones.add_parser("promover")
    alias.add_argument("version")
    exp = acciones.add_parser("exportar")
    exp.add_argument("--run-id")
    exp.add_argument("--umbral", type=float)
    exp.add_argument("--destino", type=Path, default=RUTA)
    args = parser.parse_args()
    if args.accion == "registrar":
        registrar(args.modelo, args.umbral, args.hojas)
    elif args.accion == "promover":
        promover(args.version)
    else:
        exportar(args.run_id, args.umbral, args.destino)
