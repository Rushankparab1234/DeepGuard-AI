FROM python:3.11-slim
WORKDIR /app
COPY backend/requirements-runtime.txt /app/backend/requirements-runtime.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 torchvision==0.29.1 && \
    pip install --no-cache-dir -r /app/backend/requirements-runtime.txt
COPY backend/app /app/backend/app
COPY backend/artifacts/deepguard_mobilenet_v3_small.pt /app/backend/artifacts/
COPY backend/artifacts/deepguard_mobilenet_v3_small.json /app/backend/artifacts/
COPY backend/artifacts/face_detection_yunet_2023mar.onnx /app/backend/artifacts/
RUN useradd --create-home --uid 10001 deepguard && \
    mkdir -p /app/backend/storage /app/backend/storage/.temporary && \
    chown -R deepguard:deepguard /app
USER deepguard
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=3)" || exit 1
CMD ["uvicorn", "app.main:app", "--app-dir", "backend", "--host", "0.0.0.0", "--port", "8000"]
