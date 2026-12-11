def cargar_modelo(ruta):
    return joblib.load(ruta)

def predecir_lote(modeo, viajes, version_modelo):
    """Una fila por viaje, con tres columnas: id_viaje, tarifa_estimada y version_modelo.
    """

    estimadas = modelo.predict(viajes[NUMERICAS + YA_LISTAS + CATEGORICAS])

    return pd.DataFrame({
        "id_viaje": viajes["id_viaje"],
        "tarifa_estimada": estimadas.round(2),
        "version_modelo": version_modelo
    })

if __name__ == "__main__":
    modelo = cargar_modelo(RUTA_MODELO)
    version=huella(RUTA_MODELO)
    viajes = pd.read_csv(RUTA_LOTE)

