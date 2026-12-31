FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    SALES5_HYBRID_INDEX=/data/current \
    SALES5_HYBRID_MODEL_DIR=/data/models/e5-small
WORKDIR /app
COPY requirements.lock.txt requirements.lock.txt
RUN pip install --no-cache-dir -r requirements.lock.txt
COPY sales5_hybrid sales5_hybrid
RUN useradd --uid 10001 --create-home hybrid
USER 10001:10001
EXPOSE 8001
ENTRYPOINT ["python", "-m", "sales5_hybrid", "serve", "--transport", "streamable-http", "--host", "0.0.0.0", "--port", "8001"]
