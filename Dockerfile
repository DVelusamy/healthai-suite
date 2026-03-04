FROM python:3.11-slim AS base

WORKDIR /app

# System deps for faiss-cpu, scipy, and lzma
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        liblzma-dev \
        curl && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Create data and artifact directories
RUN mkdir -p core/data/raw core/data/processed \
             core/sql/ml_artifacts/chatbot

# ── FastAPI target ────────────────────────────────────────────────
FROM base AS api
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]

# ── Streamlit target ─────────────────────────────────────────────
FROM base AS streamlit
EXPOSE 8501
CMD ["streamlit", "run", "streamlit_app/Home.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]
