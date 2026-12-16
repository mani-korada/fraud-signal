FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 \
    FRAUD_DB_PATH=/var/lib/fraudlens/alerts.sqlite3
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 fraudlens \
    && mkdir -p /var/lib/fraudlens && chown fraudlens:fraudlens /var/lib/fraudlens
COPY requirements-runtime.txt requirements-streaming.txt ./
RUN pip install --no-cache-dir -r requirements-streaming.txt
COPY fraud_api.py fraud_model.py fraud_stream.py ./
COPY dashboard/ ./dashboard/
USER fraudlens
EXPOSE 8000
CMD ["uvicorn","fraud_api:app","--host","0.0.0.0","--port","8000"]

