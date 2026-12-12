# La imagen del servicio: el mismo patron de la Semana 3 (dependencias antes
# que codigo). La imagen entrena y guarda el modelo al construirse.
#
#     docker build -t servicio-fraude .
#     docker run -p 8000:8000 servicio-fraude
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY preparacion_pagos.py servicio_fraude.py entrenar_fraude.py pagos_taxi.csv ./
RUN python entrenar_fraude.py
EXPOSE 8000

CMD ["uvicorn", "servicio_fraude:app", "--host", "0.0.0.0", "--port", "8000"]
