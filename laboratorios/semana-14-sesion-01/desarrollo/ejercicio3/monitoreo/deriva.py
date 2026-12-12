"""PSI por ventana sobre edad y posición, con referencia de entrenamiento."""
from collections import deque

import numpy as np
import pandas as pd

VENTANA = 300


def distribucion(edades, posiciones, cortes, categorias):
    edades = np.histogram(edades, bins=[-np.inf, *cortes, np.inf])[0]
    posiciones = pd.Series(posiciones, dtype="object").fillna("sin dato")
    posiciones = posiciones.where(posiciones.isin(categorias), "otra")
    conteos = posiciones.value_counts().reindex(categorias, fill_value=0).to_numpy()
    return {"edad": edades / edades.sum(), "posicion": conteos / conteos.sum()}


def referencia(datos):
    cortes = np.unique(datos.EDAD_ANIOS.quantile(np.arange(0.1, 1, 0.1))).tolist()
    categorias = sorted(set(datos.POSITION.dropna()) | {"sin dato", "otra"})
    proporciones = distribucion(datos.EDAD_ANIOS, datos.POSITION, cortes, categorias)
    return dict(cortes=cortes, categorias=categorias, ventana=VENTANA,
                frecuencias={k: v.tolist() for k, v in proporciones.items()})


def psi(base, nueva):
    base = np.maximum(base, 0.0001)
    nueva = np.maximum(nueva, 0.0001)
    return float(np.sum((nueva - base) * np.log(nueva / base)))


def medir_psi(edades, posiciones, ref):
    nuevas = distribucion(edades, posiciones, ref["cortes"], ref["categorias"])
    return {k: psi(ref["frecuencias"][k], nueva) for k, nueva in nuevas.items()}


class Monitor:
    def __init__(self, ref):
        self.ref = ref
        self.datos = deque(maxlen=ref["ventana"])

    def registrar(self, edad, posicion):
        self.datos.append((edad, posicion))

    def estado(self):
        n = len(self.datos)
        if n < self.ref["ventana"]:
            return dict(n=n, psi={}, alerta=False, ventana_completa=False)
        edad, posicion = zip(*self.datos)
        valores = medir_psi(edad, posicion, self.ref)
        return dict(n=n, psi={k: round(v, 4) for k, v in valores.items()},
                    alerta=max(valores.values()) > self.ref["umbral"], ventana_completa=True)
