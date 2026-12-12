"""API local de priorización de valoraciones."""
from collections import deque
from datetime import date, datetime, timezone
import json
import os
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from modelado.pipeline_proyecto import ENTRADAS, agregar_features


class Valoracion(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")
    PLAYER_ID: int = Field(gt=0)
    VALUATION_DATE: date
    EDAD_ANIOS: float = Field(ge=0)
    MARKET_VALUE_IN_EUR: float = Field(gt=0)
    HEIGHT_IN_CM: float | None = None
    FOOT: str | None = None
    POSITION: str | None = None
    SUB_POSITION: str | None = None
    COMPETITION_ID: str | None = None
    VALOR_PREVIO_12M_EUR: float | None = None
    VARIACION_PREVIA_12M_PCT: float | None = None
    DESFASE_PREVIO_12M_DIAS: float | None = None
    PARTIDOS_180D: float | None = None
    MINUTES_PLAYED_180D: float | None = None
    GOALS_180D: float | None = None
    ASSISTS_180D: float | None = None
    PARTIDOS_365D: float | None = None
    MINUTES_PLAYED_365D: float | None = None
    GOALS_365D: float | None = None
    ASSISTS_365D: float | None = None
    TIENE_PARTIDOS_180D: Literal[0, 1]
    TIENE_PARTIDOS_365D: Literal[0, 1]


def crear_app(artefacto=None, ruta_registro=None, referencia=None):
    from monitoreo.deriva import Monitor

    app = FastAPI(title="Riesgo de depreciación")
    ruta = Path(ruta_registro or os.environ.get("REGISTRO_PREDICCIONES", "monitoreo/predicciones.jsonl"))
    candado = Lock()
    latencias = deque(maxlen=10_000)
    peticiones = validacion = errores = 0
    monitor = Monitor(referencia) if referencia is not None else None

    @app.middleware("http")
    async def contar(peticion, siguiente):
        nonlocal peticiones, validacion, errores
        if peticion.url.path != "/predecir":
            return await siguiente(peticion)
        inicio = perf_counter()
        codigo = 500
        try:
            respuesta = await siguiente(peticion)
            codigo = respuesta.status_code
            return respuesta
        finally:
            with candado:
                peticiones += 1
                validacion += codigo == 422
                errores += codigo >= 500
                latencias.append(1000 * (perf_counter() - inicio))

    @app.get("/salud")
    def salud():
        return {"modelo_cargado": artefacto is not None,
                "version_modelo": artefacto["version"] if artefacto else None}

    @app.post("/predecir")
    def predecir(valoracion: Valoracion):
        if artefacto is None:
            raise HTTPException(503, "El servicio aún no tiene un modelo exportado.")
        bruto = pd.DataFrame([valoracion.model_dump(exclude_none=True)], columns=list(Valoracion.model_fields))
        entradas = agregar_features(bruto)[ENTRADAS]
        prob = float(artefacto["modelo"].predict_proba(entradas)[0, 1])
        resultado = {
            "id_prediccion": uuid4().hex, "version_modelo": artefacto["version"],
            "probabilidad_depreciacion": round(prob, 6), "revisar": prob >= artefacto["umbral"],
        }
        linea = dict(resultado, momento=datetime.now(timezone.utc).isoformat(),
                     entrada=valoracion.model_dump(mode="json"), umbral=artefacto["umbral"])
        with candado:
            ruta.parent.mkdir(parents=True, exist_ok=True)
            with ruta.open("a", encoding="utf-8") as archivo:
                archivo.write(json.dumps(linea, allow_nan=False) + "\n")
            if monitor:
                monitor.registrar(valoracion.EDAD_ANIOS, valoracion.POSITION)
        return resultado

    @app.get("/metricas")
    def metricas():
        with candado:
            p50, p95 = np.percentile(latencias, [50, 95]) if latencias else (0, 0)
            return dict(peticiones=peticiones, errores_validacion=validacion, errores_servidor=errores,
                        p50_ms=round(float(p50), 3), p95_ms=round(float(p95), 3))

    @app.get("/deriva")
    def deriva():
        if monitor is None:
            raise HTTPException(503, "El servicio aún no tiene una referencia de deriva.")
        with candado:
            return monitor.estado()

    return app


archivo_modelo = Path(os.environ.get("MODELO_PROYECTO", Path(__file__).with_name("modelo.joblib")))
archivo_referencia = Path(os.environ.get("REFERENCIA_PROYECTO", "monitoreo/referencia.json"))
app = crear_app(
    joblib.load(archivo_modelo) if archivo_modelo.is_file() else None,
    referencia=json.loads(archivo_referencia.read_text()) if archivo_referencia.is_file() else None,
)
