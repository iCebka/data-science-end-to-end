from pathlib import Path


def ruta_gold(nombre):
    csv = Path('our_dataset') / nombre
    comprimido = csv.with_suffix('.csv.gz')
    return comprimido if comprimido.is_file() else csv
