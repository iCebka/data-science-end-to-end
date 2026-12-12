"""Prepara la valoración sin incorporar información posterior."""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

OBJETIVO = "TARGET_DEPRECIACION_40"
FECHA = "VALUATION_DATE"
CORTE = pd.Timestamp("2023-02-09")
SEPARACION = pd.Timedelta(days=430)
NUMERICAS = [
    "EDAD_ANIOS", "HEIGHT_IN_CM", "MARKET_VALUE_IN_EUR", "VALOR_PREVIO_12M_EUR",
    "VARIACION_PREVIA_12M_PCT", "DESFASE_PREVIO_12M_DIAS",
    "PARTIDOS_180D", "MINUTES_PLAYED_180D", "GOALS_180D", "ASSISTS_180D",
    "PARTIDOS_365D", "MINUTES_PLAYED_365D", "GOALS_365D", "ASSISTS_365D",
    "CAIDA_PREVIA_20",
]
CATEGORICAS = ["FOOT", "POSITION", "SUB_POSITION", "COMPETITION_ID"]
YA_LISTAS = ["ES_MAYOR_30", "TIENE_PARTIDOS_180D", "TIENE_PARTIDOS_365D"]
ENTRADAS = NUMERICAS + CATEGORICAS + YA_LISTAS
DATOS_CURSO = (
    "semana-08-sesion-02/desarrollo/plantilla-eda/output/modelo_etiquetado.csv"
)


def ruta_datos():
    raiz = Path(__file__).resolve()
    for carpeta in raiz.parents:
        for relativo in (DATOS_CURSO, f"laboratorios/{DATOS_CURSO}"):
            candidato = carpeta / relativo
            if candidato.is_file():
                return candidato
    raise FileNotFoundError("Indica la ruta de modelo_etiquetado.csv.")


def agregar_features(datos):
    datos = datos.copy()
    datos["ES_MAYOR_30"] = datos["EDAD_ANIOS"].ge(30).astype(int)
    previa = datos["VARIACION_PREVIA_12M_PCT"]
    datos["CAIDA_PREVIA_20"] = previa.le(-20).astype(float).where(previa.notna())
    return datos


def separar(datos, corte=CORTE):
    # TODO: decide como dividir. Si tus filas tienen fecha y vas a predecir
    # el futuro, divide por fecha (entrenamiento antes de una fecha de corte,
    # prueba despues) en vez de al azar.
    fechas = pd.to_datetime(datos[FECHA])
    return datos.loc[fechas < pd.Timestamp(corte) - SEPARACION], datos.loc[fechas >= corte]


def cargar_y_dividir(ruta=None, corte=CORTE):
    # TODO: el archivo de tu proyecto, con las 2 features de la sesion pasada
    # ya agregadas (o el script que las agrega, antes de esta linea).
    datos = agregar_features(pd.read_csv(ruta or ruta_datos(), parse_dates=[FECHA]))
    entrenamiento, prueba = separar(datos, corte)
    return entrenamiento, prueba


def construir_preparacion():
    return ColumnTransformer([
        ("numericas", Pipeline([
            ("imputar", SimpleImputer(strategy="median", add_indicator=True)),
            ("escalar", StandardScaler()),
        ]), NUMERICAS),
        ("categoricas", Pipeline([
            ("imputar", SimpleImputer(strategy="most_frequent")),
            ("codificar", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAS),
        ("ya_listas", "passthrough", YA_LISTAS),
    ])
