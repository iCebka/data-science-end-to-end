import pandas as pd
import numpy as np

from modelado.pipeline_proyecto import (
    CATEGORICAS, ENTRADAS, FECHA, NUMERICAS, OBJETIVO, YA_LISTAS,
    agregar_features, construir_preparacion, separar,
)
from modelado.validacion import errores


def test_features_y_dato_faltante():
    datos = pd.DataFrame({"EDAD_ANIOS": [29, 30, 35], "VARIACION_PREVIA_12M_PCT": [-19, -20, np.nan]})
    salida = agregar_features(datos)
    assert salida.ES_MAYOR_30.tolist() == [0, 1, 1]
    assert salida.CAIDA_PREVIA_20.iloc[:2].tolist() == [0, 1]
    assert pd.isna(salida.CAIDA_PREVIA_20.iloc[2])


def test_separacion_deja_madurar_la_etiqueta():
    corte = pd.Timestamp("2023-02-09")
    datos = pd.DataFrame({FECHA: pd.to_datetime(["2021-12-05", "2021-12-06", "2023-02-09"])})
    ent, prueba = separar(datos, corte)
    assert list(ent.index) == [0]
    assert list(prueba.index) == [2]


def test_preparacion_ignora_etiqueta_y_acepta_categoria_nueva():
    assert {OBJETIVO, FECHA, "PLAYER_ID", "FECHA_VALUACION_FUTURA"}.isdisjoint(ENTRADAS)
    base = pd.DataFrame([{**dict.fromkeys(NUMERICAS + YA_LISTAS, 0), **dict.fromkeys(CATEGORICAS, "base")}])
    otra = base.assign(COMPETITION_ID="otra")
    p = construir_preparacion()
    assert p.fit_transform(base).shape == p.transform(otra).shape


def test_metrica_de_costo():
    assert errores([1, 1, 0, 0], [0, 1, 1, 0]) == {"fn": 1, "fp": 1, "costo_1000": 1000}
