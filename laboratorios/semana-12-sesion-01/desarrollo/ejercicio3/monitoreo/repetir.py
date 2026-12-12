"""Reenvía una muestra cronológica y exporta el informe del laboratorio."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient
import joblib
import pandas as pd

from modelado.pipeline_proyecto import FECHA, OBJETIVO, cargar_y_dividir
from monitoreo.desempeno import CLAVES, FECHA_LABEL, evaluar, por_edad
from servicio.api import Valoracion, crear_app


def repetir(artefacto, verdad, destino):
    _, prueba = cargar_y_dividir()
    prueba = prueba[prueba[FECHA] < pd.Timestamp("2023-10-01")]
    periodos = prueba.groupby(prueba[FECHA].dt.to_period("M"))
    muestras = pd.concat([mes.sample(min(300, len(mes)), random_state=42) for _, mes in periodos])
    entradas = muestras[list(Valoracion.model_fields)].copy()
    entradas[FECHA] = entradas[FECHA].dt.strftime("%Y-%m-%d")
    entradas = entradas.astype(object).where(entradas.notna(), None)
    with TemporaryDirectory() as temp:
        registro = Path(temp) / "predicciones.jsonl"
        cliente = TestClient(crear_app(artefacto, registro))
        for entrada in entradas.to_dict("records"):
            r = cliente.post("/predecir", json=entrada)
            r.raise_for_status()
        metricas = cliente.get("/metricas").json()
        assert metricas["peticiones"] == len(entradas) and metricas["errores_servidor"] == 0
        p = pd.read_json(registro, lines=True)
        predicciones = p.drop(columns="entrada").join(pd.json_normalize(p.entrada)[CLAVES + ["EDAD_ANIOS"]])
        y = pd.read_csv(verdad, usecols=CLAVES + [OBJETIVO, FECHA_LABEL])
        corte = pd.Timestamp("2024-09-30")
        destino.mkdir(parents=True, exist_ok=True)
        mensual = evaluar(predicciones, y, corte)
        grupo = por_edad(predicciones, y, corte)
        mensual.to_csv(destino / "desempeno.csv", index=False, float_format="%.6f")
        grupo.to_csv(destino / "grupos.csv", index=False, float_format="%.6f")
        print(metricas)
        print(mensual.round(3).to_string(index=False))
        print(grupo.round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("modelo", type=Path, help="Instantánea exportada")
    parser.add_argument("verdad", type=Path, help="Etiquetas y fechas futuras exportadas en 08-02")
    parser.add_argument("destino", type=Path)
    args = parser.parse_args()
    repetir(joblib.load(args.modelo), args.verdad, args.destino)
