"""Ejercicio 2: relaciones entre variables de viajes_taxi.csv.

Corre el script con:

    python3 ejercicio2_relaciones.py

Al final se imprime una comprobacion por cada TODO. No la modifiques:
cuando las cinco digan OK, pasa a los hallazgos del README.
"""
import os

import matplotlib.pyplot as plt
import pandas as pd

# Ejecutar desde plantilla-ejercicio2/ (o mediante Docker Compose).

output_path = 'output/ejercicio2'
os.makedirs(output_path+"/figures", exist_ok=True)
viajes = pd.read_csv("viajes_taxi.csv")

print("=== Ejercicio 2: relaciones entre variables ===")
print(f"Viajes originales: {len(viajes)}")

# TODO 1: quita solo los errores que el Ejercicio 1 ya confirmo (tarifa
# 999.99 y duracion negativa). No quites los demas atipicos. Imprime
# cuantas filas quedan.
error_tarifa = viajes["tarifa"].eq(999.99)
error_duracion = viajes["duracion_min"].lt(0)
limpios = viajes.loc[~(error_tarifa | error_duracion)].copy()

print(f"Tarifas 999.99: {error_tarifa.sum()}")
print(f"Duraciones negativas: {error_duracion.sum()}")
print(f"Viajes que quedan: {len(limpios)}")

# TODO 2: grafico de dispersion de distancia_km (eje x) contra tarifa
# (eje y), guardado en figuras/distancia_vs_tarifa.png. Mira el grafico
# antes de seguir: busca puntos que no sigan la tendencia general y
# cuentalos con un filtro.
plt.figure(figsize=(8, 5))
dispersion = plt.scatter(limpios["distancia_km"], limpios["tarifa"], alpha=0.4, s=14)
plt.title("Distancia vs. tarifa")
plt.xlabel("Distancia (km)")
plt.ylabel("Tarifa (USD)")
plt.tight_layout()
plt.savefig(output_path+"/figures/distancia_vs_tarifa.png", dpi=150)
plt.close()

# Contamos los puntos en la banda horizontal de tarifa = 70 USD.
viajes_70 = limpios[limpios["tarifa"].eq(70)]
print("\n--- Distancia contra tarifa ---")
print(f"Viajes con tarifa exactamente 70 USD: {len(viajes_70)}")
if not viajes_70.empty:
    print(
        "Distancia de esos viajes: "
        f"{viajes_70['distancia_km'].min():.2f} a "
        f"{viajes_70['distancia_km'].max():.2f} km"
    )
print(f"Correlacion distancia-tarifa: {limpios['distancia_km'].corr(limpios['tarifa']):.4f}")

# TODO 3: resumen_propina, con la propina promedio, la cantidad de viajes
# y la cantidad de viajes con propina 0, por metodo de pago.
# dropna=False permite mostrar tambien los viajes sin metodo registrado.
resumen_propina = (
    limpios.groupby("metodo_pago", dropna=False)
    .agg(
        viajes=("propina", "size"),
        propina_promedio=("propina", "mean"),
        propinas_cero=("propina", lambda valores: valores.eq(0).sum()),
    )
)
resumen_propina["porcentaje_cero"] = (
    100 * resumen_propina["propinas_cero"] / resumen_propina["viajes"]
)
print("\n--- Propina por metodo de pago ---")
print(resumen_propina.round(2).to_string())

# TODO 4: correlaciones, la correlacion de distancia_km, duracion_min,
# pasajeros y propina con la tarifa.
columnas = ["distancia_km", "duracion_min", "pasajeros", "propina", "tarifa"]
correlaciones = limpios[columnas].corr()["tarifa"].drop("tarifa")
print("\n--- Correlaciones con la tarifa ---")
print(correlaciones.round(4).to_string())

# TODO 5: cuantos viajes tienen pasajeros vacio y cuantos tienen 0.
pasajeros_vacios = limpios["pasajeros"].isna().sum()
pasajeros_cero = limpios["pasajeros"].eq(0).sum()
print("\n--- Calidad de la variable pasajeros ---")
print(f"Viajes con pasajeros vacio: {pasajeros_vacios}")
print(f"Viajes con pasajeros en 0: {pasajeros_cero}")
print(f"\nGrafico guardado en {output_path}/figures/distancia_vs_tarifa.png")

def comprobar(numero, condicion):
    print(f"TODO {numero}: {'OK' if condicion else 'revisa'}")


print()
print("Comprobacion")
comprobar(1, len(limpios) == 2975)
comprobar(2, len(dispersion.get_offsets()) == len(limpios))
comprobar(3, resumen_propina.index.notna().sum() == 2)
comprobar(4, round(float(correlaciones["distancia_km"]), 2) == 0.96)
comprobar(5, pasajeros_vacios == 119 and pasajeros_cero == 19)
