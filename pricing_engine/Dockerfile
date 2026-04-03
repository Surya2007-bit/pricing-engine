# ── Stage 1: train ────────────────────────────────────────────────────────────
FROM python:3.11-slim AS trainer

WORKDIR /workspace

# Install training dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY model_training/ model_training/
COPY app/ app/

# Train model and save artefact into app/
RUN python model_training/train.py

# ── Stage 2: serve ────────────────────────────────────────────────────────────
FROM python:3.11-slim AS server

WORKDIR /app

# Runtime dependencies only (no heavy training libs)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy app code + trained artefact from trainer stage
COPY --from=trainer /workspace/app/ .

EXPOSE 8000

# Health-check so Docker / orchestrators can monitor the container
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
