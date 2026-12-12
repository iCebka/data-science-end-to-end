"""Compara el ensamblaje, la red y la respuesta guardada del LLM."""
from io import StringIO
from pathlib import Path
import sys

import pandas as pd

for padre in Path(__file__).resolve().parents:
    proyecto = padre / "semana-12-sesion-01/desarrollo/ejercicio3"
    if proyecto.is_dir():
        sys.path.insert(0, str(proyecto))
        break

from modelado.modelos import evaluar, medir
from modelado.pipeline_proyecto import ENTRADAS, OBJETIVO, cargar_y_dividir

LEGIBLES = [
    "EDAD_ANIOS",
    "POSITION",
    "SUB_POSITION",
    "MARKET_VALUE_IN_EUR",
    "VALOR_PREVIO_12M_EUR",
    "VARIACION_PREVIA_12M_PCT",
    "ES_MAYOR_30",
    "CAIDA_PREVIA_20",
    "PARTIDOS_365D",
    "MINUTES_PLAYED_365D",
    "GOALS_365D",
    "ASSISTS_365D",
]

origen = Path("features_proyecto.csv")
ent, prueba = cargar_y_dividir(origen if origen.is_file() else None)
X_ent, X_prueba = ent[ENTRADAS], prueba[ENTRADAS]
y_ent, y_prueba = ent[OBJETIVO], prueba[OBJETIVO]
indices = pd.concat([
    y_prueba[y_prueba == 0].sample(5, random_state=7),
    y_prueba[y_prueba == 1].sample(5, random_state=7),
]).sample(frac=1, random_state=7).index
muestra, y_muestra = X_prueba.loc[indices], y_prueba.loc[indices]
salida = Path("output/ejercicio3")
salida.mkdir(parents=True, exist_ok=True)
predicciones = pd.DataFrame({"target_real": y_muestra}, index=indices)
filas = []

for nombre in ("gradient boosting", "red neuronal"):
    modelo, medidas = evaluar(nombre, ent, prueba)
    pred = modelo.predict(muestra)
    predicciones[nombre] = pred
    fila = dict(modelo=nombre, balanced_acc_prueba=medidas["balanced_acc_prueba"],
                segundos_entrenamiento=medidas["segundos"])
    fila.update({f"{k}_10": v for k, v in medir(y_muestra, pred).items()})
    filas.append(fila)
    if nombre == "red neuronal":
        red = modelo.named_steps["modelo"]
        print("Parámetros de la red:", sum(x.size for x in red.coefs_ + red.intercepts_))

idx_ejemplos = pd.concat([
    y_ent[y_ent == 0].sample(15, random_state=7),
    y_ent[y_ent == 1].sample(15, random_state=7),
]).sample(frac=1, random_state=7).index
ejemplos = X_ent.loc[idx_ejemplos, LEGIBLES].copy()
ejemplos[OBJETIVO] = y_ent.loc[idx_ejemplos]
sin_etiqueta = muestra[LEGIBLES].copy()
prompt = (
    "Eres un clasificador de depreciacion del valor de mercado "
    "de futbolistas.\n"
    "Predice si el valor de mercado disminuira al menos un 40% "
    "aproximadamente 12 meses despues de la valoracion actual "
    "(con tolerancia de 65 dias).\n\n"
    "La etiqueta es 1 si ocurre esa depreciacion y 0 si no ocurre. "
    "Las variables describen informacion conocida en la fecha "
    "de valoracion. Los valores vacios indican datos faltantes.\n\n"
    "Los ejemplos historicos estan balanceados deliberadamente: "
    "no representan la frecuencia real de depreciaciones.\n"
    "Responde solamente con 10 numeros, cada uno 0 o 1, "
    "uno por linea y en el mismo orden. No agregues texto.\n\n"
    "Ejemplos historicos con etiqueta:\n"
    + ejemplos.to_csv(index=False, na_rep="")
    + "\nFutbolistas sin etiqueta:\n"
    + sin_etiqueta.to_csv(index=False, na_rep="")
)

ruta_prompt = salida / "prompt_llm.txt"
ruta_respuestas = salida / "respuestas_llm.txt"
if ruta_respuestas.exists():
    prompt_guardado = ruta_prompt.read_text(encoding="utf-8")
    # Las versiones de pandas pueden redondear el último decimal del CSV.
    marca = "Ejemplos historicos con etiqueta:\n"
    separador = "\nFutbolistas sin etiqueta:\n"
    anterior, nuevo = prompt_guardado.split(marca), prompt.split(marca)
    if anterior[0] != nuevo[0]:
        raise ValueError("Las instrucciones del prompt cambiaron.")
    for a, b in zip(anterior[1].split(separador), nuevo[1].split(separador), strict=True):
        pd.testing.assert_frame_equal(pd.read_csv(StringIO(a)), pd.read_csv(StringIO(b)),
                                      check_exact=False, rtol=1e-12, atol=1e-12)
    prompt = prompt_guardado
    llm = [int(l) for l in ruta_respuestas.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(llm) != 10 or not set(llm) <= {0, 1}:
        raise ValueError("Se esperaban 10 etiquetas binarias.")
    filas.append(dict(modelo="LLM", **{f"{k}_10": v for k, v in medir(y_muestra, llm).items()}))
    predicciones["LLM"] = llm

ruta_prompt.write_text(prompt, encoding="utf-8")
tabla = pd.DataFrame(filas)
tabla.to_csv(salida / "resultados_comparacion.csv", index=False, float_format="%.6f")
predicciones.to_csv(salida / "predicciones_10.csv", index=False)
print(tabla.round(4).to_string(index=False))
