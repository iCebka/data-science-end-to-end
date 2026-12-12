FROM python:3.11-slim
WORKDIR /app
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY modelado/ modelado/
COPY servicio/__init__.py servicio/api.py servicio/modelo.joblib servicio/
COPY monitoreo/__init__.py monitoreo/deriva.py monitoreo/referencia.json monitoreo/
CMD ["uvicorn", "servicio.api:app", "--host", "0.0.0.0", "--port", "8000"]
