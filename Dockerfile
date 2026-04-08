# ─────────────────────────────────────────────────────────────────────────────
# Personal Finance Coach — OpenEnv
# Hugging Face Spaces compatible Docker image (port 7860)
# ─────────────────────────────────────────────────────────────────────────────
FROM python:3.11-slim

# Non-root user (HF Spaces requirement)
RUN useradd -m -u 1000 appuser

WORKDIR /app

# Install dependencies first (layer-cache friendly)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY server/ ./server/
COPY openenv.yaml .

# Ownership
RUN chown -R appuser:appuser /app
USER appuser

# HF Spaces default port
EXPOSE 7860

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

CMD ["uvicorn", "server.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
