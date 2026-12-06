FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
WORKDIR /service
COPY requirements*.txt ./
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home autoflow \
    && mkdir /data && chown autoflow:autoflow /data
COPY app app
USER autoflow
ENV AUTOFLOW_DATA_DIR=/data
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
