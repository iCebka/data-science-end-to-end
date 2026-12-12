"""Genera dos diapositivas de una página a partir de los resultados."""
import argparse
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

ANCHO, ALTO = 864, 486
TINTA = colors.HexColor("#163538")
VERDE = colors.HexColor("#126A61")
GRIS = colors.HexColor("#DCE7E4")
FONDO = colors.HexColor("#F4F7F4")


def texto(c, x, y, ancho, contenido, tam=15, negrita=False, color=TINTA):
    estilo = ParagraphStyle("texto", fontName="Helvetica-Bold" if negrita else "Helvetica",
                            fontSize=tam, leading=tam * 1.23, textColor=color)
    p = Paragraph(contenido, estilo)
    _, alto = p.wrap(ancho, ALTO)
    p.drawOn(c, x, y-alto)


def inicio(ruta, titulo, bajada):
    c = canvas.Canvas(str(ruta), pagesize=(ANCHO, ALTO))
    c.setFillColor(FONDO)
    c.rect(0, 0, ANCHO, ALTO, fill=1, stroke=0)
    c.setFillColor(VERDE)
    c.rect(0, ALTO-9, ANCHO, 9, fill=1, stroke=0)
    texto(c, 48, 450, 770, titulo, 28, True)
    texto(c, 48, 400, 770, bajada, 14)
    return c


def encabezado(c, x, y, titulo, parrafo):
    texto(c, x, y, 355, titulo, 15, True, VERDE)
    texto(c, x, y-28, 355, parrafo, 14)


def barras(c, valores):
    maximo = 450
    for (nombre, valor, color), y in zip(valores, [323, 269]):
        texto(c, 50, y+20, 260, nombre, 14, True)
        c.setFillColor(color)
        c.roundRect(220, y-4, 370 * valor/maximo, 22, 4, fill=1, stroke=0)
        texto(c, 232 + 370 * valor/maximo, y+18, 120, f"{valor:.0f}", 16, True)


def generar(validacion, salida):
    tabla = pd.read_csv(validacion / "prueba_final.csv")
    modelo = tabla.query('modelo == "gradient boosting" and umbral == 0.7').iloc[0]
    base = tabla.query('modelo == "sin alerta"').iloc[0]
    pliegues = pd.read_csv(validacion / "pliegues.csv")
    temporal = pliegues.query('esquema == "temporal" and modelo == "gradient boosting"').balanced_acc.mean()
    recall = 100*modelo.recall
    puntaje = f"{temporal:.4f}".replace(".", ",")
    recall_txt = f"{recall:.1f}".replace(".", ",")
    c = inicio(salida / "resultados_tecnico.pdf", "El umbral elegido omite seis de cada diez caídas",
               "Depreciación del valor de mercado · Prueba temporal de 90 018 valoraciones")
    barras(c, [("Sin alertas", base.costo_1000, GRIS), ("Gradient boosting", modelo.costo_1000, VERDE)])
    texto(c, 220, 245, 470, "Unidades de revisión por cada 1 000 valoraciones", 12)
    encabezado(c, 48, 203, "Validación y umbral",
               f"Cuatro pliegues temporales, con 430 días de separación. Balanced accuracy media de {puntaje} con umbral 0,50. Con el umbral de costo 0,70, el recall final fue {recall_txt} %.")
    encabezado(c, 452, 203, "Monitoreo y límite",
               "En la simulación conceptual el PSI quedó en 0,0504 para edad, pero el recall cayó de 35,3 % a 16,8 %. La etiqueta requiere una valoración futura y una ventana de hasta unos 14 meses.")
    texto(c, 48, 52, 772, "Costo simulado. Un falso positivo vale 1 unidad y un falso negativo 3. Fuente: pliegues, prueba final y simulación del laboratorio.", 10)
    c.save()
    c = inicio(salida / "resultados_ejecutivo.pdf", "Probemos la lista como apoyo a la revisión",
               "Decisión propuesta para Fichajes · Prueba histórica sobre valoraciones de futbolistas")
    texto(c, 48, 341, 745, f"{base.costo_1000:.0f} → {modelo.costo_1000:.0f}", 60, True, VERDE)
    texto(c, 48, 253, 745, "Unidades de revisión estimadas por cada 1 000 valoraciones", 18)
    encabezado(c, 48, 203, "Qué pedimos",
               "Un piloto con revisión humana. Medir el tiempo por expediente y comparar la lista con el orden de revisión habitual.")
    encabezado(c, 452, 203, "Qué riesgo queda",
               "Se omitieron 61 de cada 100 caídas en la prueba. La confirmación puede demorar unos 14 meses. La lista prioriza expedientes. La decisión sigue en Fichajes.")
    texto(c, 48, 52, 772, "Simulación. Se asigna una unidad a una revisión innecesaria y tres a una depreciación omitida.", 10)
    c.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("validacion", type=Path)
    parser.add_argument("salida", type=Path)
    args = parser.parse_args()
    generar(args.validacion, args.salida)
