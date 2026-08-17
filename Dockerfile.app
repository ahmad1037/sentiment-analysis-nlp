# Lightweight, CPU-only image that serves the Streamlit demo app.
# Build with pre-trained model artifacts mounted in (see docker-compose.yml) -
# this image does not train anything itself.

FROM python:3.11-slim

WORKDIR /app

# Minimal system deps: curl for the healthcheck, build-essential for any
# packages that need to compile (e.g. some scikit-learn/numpy wheels on
# less common platforms).
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

# CPU-only torch wheel - much smaller than the default CUDA build and all
# that's needed for serving inference in the app.
RUN pip install --no-cache-dir \
    --default-timeout=1200 \
    --retries=10 \
    torch \
    --index-url https://download.pytorch.org/whl/cpu

COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY src/ src/
COPY app/ app/

# models/ and data/ are intentionally NOT copied in - they're mounted as
# volumes at runtime (see docker-compose.yml) so you can retrain without
# rebuilding the image, and so the image itself stays small.

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
    CMD curl --fail http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
