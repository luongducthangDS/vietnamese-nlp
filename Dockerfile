FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY vnlp/ vnlp/
COPY artifacts/results.json artifacts/thresholds.json artifacts/
# Demo image: open data + light models trained at build time (TF-IDF + CRF, no API key, no PhoBERT).
RUN python -c "from vnlp.data import download; download()" && python -m vnlp.train classic && rm -rf data artifacts/preds
ENV ARTIFACTS_DIR=/app/artifacts TOPIC_MODEL=tfidf_lr NER_MODEL=crf PORT=8001
EXPOSE 8001
HEALTHCHECK CMD python -c "import os,urllib.request;urllib.request.urlopen('http://localhost:'+os.environ['PORT']+'/healthz')"
CMD ["sh", "-c", "uvicorn vnlp.api:app --host 0.0.0.0 --port ${PORT}"]
