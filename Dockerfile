# The model service with the two CNN versions only: no training code, no data, no secrets.
FROM python@sha256:608ead88b4be5e5f73e861b3fc7cc07076c9565a907051140a252e4d7be36534
WORKDIR /app
COPY requirements-service.txt .
RUN pip install --no-cache-dir -r requirements-service.txt && useradd --no-create-home --uid 10001 service
COPY src/__init__.py src/config.py src/preprocess.py src/runtime.py src/service.py src/
COPY models/preprocess.json models/CNN_fp32.onnx models/CNN_int8.onnx models/
USER service
ENV PORT=8000 SERVE_MODELS=CNN PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD ["python", "-c", "import os,urllib.request as u; u.urlopen('http://127.0.0.1:'+os.environ['PORT']+'/health', timeout=2)"]
CMD ["sh", "-c", "exec uvicorn src.service:app --host 0.0.0.0 --port $PORT --workers 1"]
