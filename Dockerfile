# Use an official Python runtime as a parent image
FROM python:3.10-slim

# Set the working directory in the container
WORKDIR /app

# Keep HuggingFace model cache inside the image and silence Chroma telemetry
ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    ANONYMIZED_TELEMETRY=False

# Copy requirements first so Docker caches the dependency layer
COPY requirements.txt .

# Install Python packages without pip cache to keep image size smaller
RUN pip install --no-cache-dir -r requirements.txt

# Pre-cache the embedding model inside the image for fast cloud startups
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

# Copy application code, knowledge base, and scripts
COPY ./app /app/app
COPY ./data /app/data
COPY ./scripts /app/scripts

# Default port (Render / PaaS platforms override via $PORT)
ENV PORT=8000
EXPOSE 8000

# Single worker prevents ChromaDB SQLite write-lock contention and keeps RAM compact
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
