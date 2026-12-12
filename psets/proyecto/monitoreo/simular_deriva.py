"""Mide la variación normal y simula dos cambios sobre la prueba histórica."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from modelado.modelos import medir
from modelado.pipeline_proyecto import OBJETIVO, ENTRADAS, cargar_y_dividir
from modelado.validacion import errores
from monitoreo.deriva import VENTANA, medir_psi, referencia


def simular(artefacto, destino):
    entrenamiento, prueba = cargar_y_dividir()
    ref = referencia(entrenamiento)
    rng = np.random.default_rng(42)
    # Las ventanas normales se extraen del mismo período de prueba.
    normales = []
    for _ in range(200):
        muestra = prueba.iloc[rng.choice(len(prueba), VENTANA, replace=False)]
        normales.append(max(medir_psi(muestra.EDAD_ANIOS, muestra.POSITION, ref).values()))
    ref["umbral"] = float(np.quantile(normales, 0.95))
    normales = np.asarray(normales)
    fija = prueba.iloc[rng.choice(len(prueba), VENTANA, replace=False)]
    pesos = np.where(prueba.EDAD_ANIOS.ge(30), 5, 1).astype(float)
    datos = prueba.iloc[rng.choice(len(prueba), VENTANA, replace=False, p=pesos / pesos.sum())]
    y_conceptual = fija[OBJETIVO].to_numpy().copy()
    nuevos = fija.EDAD_ANIOS.lt(25).to_numpy() & (y_conceptual == 0) & (rng.random(VENTANA) < 0.45)
    y_conceptual[nuevos] = 1
    filas = []
    for caso, muestra, y in (
        ("normal", fija, fija[OBJETIVO]), ("datos", datos, datos[OBJETIVO]),
        ("conceptual", fija, y_conceptual),
    ):
        prob = artefacto["modelo"].predict_proba(muestra[ENTRADAS])[:, 1]
        pred = prob >= artefacto["umbral"]
        valores = medir_psi(muestra.EDAD_ANIOS, muestra.POSITION, ref)
        filas.append(dict(caso=caso, **valores, alerta=max(valores.values()) > ref["umbral"],
                          **medir(y, pred), **errores(y, pred)))
    destino.mkdir(parents=True, exist_ok=True)
    (destino / "referencia.json").write_text(json.dumps(ref, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(filas).to_csv(destino / "simulacion_deriva.csv", index=False, float_format="%.6f")
    print(f"Umbral PSI: {ref['umbral']:.4f}. Alertas en ventanas normales: {(normales > ref['umbral']).sum()}/200.")
    print(pd.DataFrame(filas).round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("modelo", type=Path)
    parser.add_argument("destino", type=Path)
    args = parser.parse_args()
    simular(joblib.load(args.modelo), args.destino)
