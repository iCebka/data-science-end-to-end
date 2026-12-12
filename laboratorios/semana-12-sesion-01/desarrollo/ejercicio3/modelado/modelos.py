"""Modelos y métricas usados a partir de la Semana 10."""
import time

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from .pipeline_proyecto import ENTRADAS, OBJETIVO, construir_preparacion

MODELOS = ("linea base", "regresion logistica", "gradient boosting", "red neuronal")


def estimador(nombre):
    modelos = {
        "linea base": DummyClassifier(strategy="most_frequent"),
        "regresion logistica": LogisticRegression(C=1, class_weight="balanced", max_iter=500, random_state=42),
        "gradient boosting": HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=15, learning_rate=0.08, l2_regularization=1,
            class_weight="balanced", random_state=42,
        ),
        "red neuronal": MLPClassifier(
            hidden_layer_sizes=(64,), max_iter=200, batch_size=512, early_stopping=True,
            n_iter_no_change=10, random_state=42,
        ),
    }
    return modelos[nombre]


def entrenar(nombre, datos, **parametros):
    modelo = estimador(nombre).set_params(**parametros)
    pipeline = Pipeline([("preparar", construir_preparacion()), ("modelo", modelo)])
    y = datos[OBJETIVO]
    opciones = {}
    if nombre == "red neuronal":
        opciones["modelo__sample_weight"] = compute_sample_weight("balanced", y)
    inicio = time.perf_counter()
    pipeline.fit(datos[ENTRADAS], y, **opciones)
    return pipeline, time.perf_counter() - inicio


def medir(y, pred):
    return {
        "balanced_acc": balanced_accuracy_score(y, pred),
        "f1": f1_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
    }


def evaluar(nombre, entrenamiento, prueba):
    modelo, segundos = entrenar(nombre, entrenamiento)
    resultado = {"modelo": nombre, "segundos": segundos}
    for periodo, datos in (("entrenamiento", entrenamiento), ("prueba", prueba)):
        resultado.update({f"{k}_{periodo}": v for k, v in medir(datos[OBJETIVO], modelo.predict(datos[ENTRADAS])).items()})
    resultado["brecha"] = resultado["balanced_acc_entrenamiento"] - resultado["balanced_acc_prueba"]
    return modelo, resultado
