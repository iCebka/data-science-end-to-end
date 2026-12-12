"""Une predicciones con valoraciones futuras y resume por mes y versión."""
import argparse
from pathlib import Path

import pandas as pd

from modelado.modelos import medir
from modelado.pipeline_proyecto import FECHA, OBJETIVO
from modelado.validacion import COSTO_FN, errores

CLAVES = ["PLAYER_ID", FECHA]
FECHA_LABEL = "FECHA_VALUACION_FUTURA"


def etiqueta_madura(datos, corte):
    ventana_fin = datos[FECHA] + pd.DateOffset(months=12) + pd.Timedelta(days=65)
    return (ventana_fin <= corte) & (datos[FECHA_LABEL] <= corte)


def evaluar(predicciones, verdad, corte):
    y = verdad[CLAVES + [OBJETIVO, FECHA_LABEL]].copy()
    y[FECHA] = pd.to_datetime(y[FECHA])
    y[FECHA_LABEL] = pd.to_datetime(y[FECHA_LABEL])
    pred = predicciones.copy()
    pred[FECHA] = pd.to_datetime(pred[FECHA])
    pred = pred.merge(y, on=CLAVES, how="left", validate="many_to_one")
    pred["mes"] = pred[FECHA].dt.to_period("M").astype(str)
    pred["madura"] = etiqueta_madura(pred, corte)
    filas = []
    for (mes, version), grupo in pred.groupby(["mes", "version_modelo"]):
        maduras = grupo[grupo.madura]
        fila = dict(mes=mes, version_modelo=version, n=len(grupo), maduras=len(maduras),
                    tasa_alertas=grupo.revisar.mean(), score_mediano=grupo.probabilidad_depreciacion.median())
        if not maduras.empty:
            y_real = maduras[OBJETIVO].astype(int)
            fila.update(errores(y_real, maduras.revisar))
            fila["sin_alerta_1000"] = 1000 * COSTO_FN * y_real.mean()
            if y_real.nunique() == 2:
                fila.update(medir(y_real, maduras.revisar))
        filas.append(fila)
    return pd.DataFrame(filas)


def leer_registro(ruta):
    p = pd.read_json(ruta, lines=True)
    return p.drop(columns="entrada").join(pd.json_normalize(p.entrada)[CLAVES])


def por_edad(predicciones, verdad, corte):
    p = predicciones.copy()
    p[FECHA] = pd.to_datetime(p[FECHA])
    y = verdad.copy()
    y[FECHA] = pd.to_datetime(y[FECHA])
    y[FECHA_LABEL] = pd.to_datetime(y[FECHA_LABEL])
    p = p.merge(y, on=CLAVES, validate="many_to_one")
    p = p.loc[etiqueta_madura(p, corte) & p[OBJETIVO].eq(1)]
    p["grupo"] = p.EDAD_ANIOS.ge(30).map({True: "30 o más", False: "menor de 30"})
    p["omision"] = ~p.revisar
    return p.groupby("grupo")["omision"].agg(positivos="size", tasa_omision="mean").reset_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("registro", type=Path)
    parser.add_argument("verdad", type=Path)
    parser.add_argument("--corte", required=True, type=pd.Timestamp)
    parser.add_argument("--salida", type=Path)
    args = parser.parse_args()
    tabla = evaluar(leer_registro(args.registro), pd.read_csv(args.verdad, usecols=CLAVES + [OBJETIVO, FECHA_LABEL]), args.corte)
    print(tabla.round(4).to_string(index=False))
    if args.salida:
        tabla.to_csv(args.salida, index=False, float_format="%.6f")
