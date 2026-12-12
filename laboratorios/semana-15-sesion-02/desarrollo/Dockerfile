FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY *.py reservas_hotel.parquet ./
ENV MLFLOW_TRACKING_URI=sqlite:////app/mlflow.db
CMD ["sh", "-ec", "python cargar.py && python entrenar.py && python registrar.py && python puntuar_semana.py 2017-08-07 && python monitorear.py && python -m pytest -q && python comprobar.py && mkdir -p /app/output && cp semana_2017-08-07.csv monitoreo.csv reubicados.csv /app/output/"]
