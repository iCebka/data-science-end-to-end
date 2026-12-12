import json

import numpy as np
from fastapi.testclient import TestClient
import pytest

from servicio.api import crear_app

VIAJE = {
    "PLAYER_ID": 123, "VALUATION_DATE": "2024-01-03", "EDAD_ANIOS": 31, "MARKET_VALUE_IN_EUR": 500_000,
    "TIENE_PARTIDOS_180D": 0, "TIENE_PARTIDOS_365D": 0, "POSITION": "Defender",
}


class Modelo:
    def predict_proba(self, entradas):
        assert entradas.ES_MAYOR_30.iloc[0] == 1
        if entradas.MARKET_VALUE_IN_EUR.iloc[0] == 1:
            raise RuntimeError("falla simulada")
        return np.asarray([[0.2, 0.8]])


@pytest.fixture
def cliente(tmp_path):
    archivo = tmp_path / "predicciones.jsonl"
    return TestClient(crear_app(dict(modelo=Modelo(), version="7", umbral=0.7), archivo),
                      raise_server_exceptions=False), archivo


def test_salud(cliente):
    assert cliente[0].get("/salud").json() == {"modelo_cargado": True, "version_modelo": "7"}


def test_prediccion_valida_y_version(cliente):
    respuesta = cliente[0].post("/predecir", json=VIAJE)
    assert respuesta.status_code == 200
    datos = respuesta.json()
    assert (datos["probabilidad_depreciacion"], datos["revisar"], datos["version_modelo"]) == (0.8, True, "7")
    linea = json.loads(cliente[1].read_text())
    assert linea["id_prediccion"] == datos["id_prediccion"] and linea["entrada"]["PLAYER_ID"] == 123


def test_metricas_separan_codigos(cliente):
    cliente, _ = cliente
    assert cliente.post("/predecir", json={}).status_code == 422
    assert cliente.post("/predecir", json=dict(VIAJE, MARKET_VALUE_IN_EUR=1)).status_code == 500
    valores = cliente.get("/metricas").json()
    assert (valores["peticiones"], valores["errores_validacion"], valores["errores_servidor"]) == (2, 1, 1)
    assert valores["p95_ms"] >= valores["p50_ms"] > 0


def test_deriva_en_una_ventana_lejana(tmp_path):
    ref = dict(cortes=[25], categorias=["Defender", "otra"], ventana=3, umbral=0.15,
               frecuencias={"edad": [0.99, 0.01], "posicion": [1, 0]})
    app = crear_app(dict(modelo=Modelo(), version="7", umbral=0.7), tmp_path / "pred.jsonl", ref)
    c = TestClient(app)
    assert c.get("/deriva").json()["ventana_completa"] is False
    for _ in range(3):
        assert c.post("/predecir", json=VIAJE).status_code == 200
    assert c.get("/deriva").json()["alerta"] is True
