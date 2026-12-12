"""Compara pliegues y fija el umbral con predicciones fuera de muestra."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .modelos import entrenar, medir
from .pipeline_proyecto import ENTRADAS, FECHA, OBJETIVO, SEPARACION, cargar_y_dividir

COSTO_FN = 3
COSTO_FP = 1
UMBRALES = np.linspace(0.05, 0.95, 19).round(2)
CANDIDATOS = ("gradient boosting", "red neuronal")


def errores(y, pred, costo_fn=COSTO_FN):
    y, pred = np.asarray(y), np.asarray(pred)
    fn = int(((y == 1) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    return {"fn": fn, "fp": fp, "costo_1000": 1000 * (costo_fn * fn + COSTO_FP * fp) / len(y)}


def pliegues_temporales(datos):
    fechas = datos[FECHA]
    # Cada ventana cubre dos años; los 430 días previos quedan fuera del ajuste.
    cortes = pd.to_datetime(["2014-01-01", "2016-01-01", "2018-01-01", "2020-01-01", "2022-01-01"])
    for inicio, fin in zip(cortes, cortes[1:]):
        ent = np.flatnonzero(fechas < inicio - SEPARACION)
        val = np.flatnonzero((fechas >= inicio) & (fechas < fin))
        yield ent, val


def validar(datos):
    aleatorio = StratifiedKFold(4, shuffle=True, random_state=42)
    esquemas = {
        "temporal": list(pliegues_temporales(datos)),
        "aleatorio": list(aleatorio.split(datos, datos[OBJETIVO])),
    }
    filas, probabilidades = [], []
    for esquema, pliegues in esquemas.items():
        for i, (ind_ent, ind_val) in enumerate(pliegues, 1):
            ent, val = datos.iloc[ind_ent], datos.iloc[ind_val]
            y = val[OBJETIVO].to_numpy()
            for nombre in CANDIDATOS:
                modelo, _ = entrenar(nombre, ent)
                prob = modelo.predict_proba(val[ENTRADAS])[:, 1]
                pred = prob >= 0.5
                filas.append(dict(esquema=esquema, modelo=nombre, pliegue=i, n=len(val),
                                  inicio=val[FECHA].min().date(), fin_ent=ent[FECHA].max().date(),
                                  **medir(y, pred), **errores(y, pred)))
                if esquema == "temporal":
                    probabilidades.append(pd.DataFrame({"modelo": nombre, "y": y, "p": prob}))
                print(esquema, i, nombre, round(filas[-1]["balanced_acc"], 4), flush=True)
    return pd.DataFrame(filas), pd.concat(probabilidades, ignore_index=True)


def elegir_umbrales(probabilidades):
    filas = []
    for nombre, muestra in probabilidades.groupby("modelo"):
        for costo in (1, 2, 3, 5):
            opciones = [(u, errores(muestra.y, muestra.p >= u, costo)) for u in UMBRALES]
            umbral, resultado = min(opciones, key=lambda par: par[1]["costo_1000"])
            filas.append(dict(modelo=nombre, costo_fn=costo, umbral=umbral, **resultado))
    return pd.DataFrame(filas)


def ejecutar(salida):
    desarrollo, prueba = cargar_y_dividir()
    pliegues, oof = validar(desarrollo)
    umbrales = elegir_umbrales(oof)
    filas = []
    for nombre in CANDIDATOS:
        modelo, _ = entrenar(nombre, desarrollo)
        prob = modelo.predict_proba(prueba[ENTRADAS])[:, 1]
        u = umbrales.query("modelo == @nombre and costo_fn == @COSTO_FN").iloc[0].umbral
        for umbral in (0.5, u):
            pred = prob >= umbral
            filas.append(dict(modelo=nombre, umbral=umbral, **medir(prueba[OBJETIVO], pred),
                              **errores(prueba[OBJETIVO], pred)))
    y = prueba[OBJETIVO]
    filas.append(dict(modelo="sin alerta", umbral=1.0, **medir(y, np.zeros(len(y))),
                      **errores(y, np.zeros(len(y)))))
    salida.mkdir(parents=True, exist_ok=True)
    for nombre, tabla in (("pliegues", pliegues), ("umbrales", umbrales), ("prueba_final", pd.DataFrame(filas))):
        tabla.to_csv(salida / f"{nombre}.csv", index=False, float_format="%.6f")
        print(tabla.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--salida", type=Path, required=True)
    ejecutar(parser.parse_args().salida)
