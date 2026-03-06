# ── Stage 1: Base Image ───────────────────────────────────────────────────────
# Use a slim Python 3.10 image to keep the final image size small
FROM python:3.10-slim

# ── Stage 2: Environment Setup ────────────────────────────────────────────────
# Prevents Python from writing .pyc files and enables unbuffered logging
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Set the working directory inside the container
WORKDIR /app

# ── Stage 3: Install Dependencies ────────────────────────────────────────────
# Copy only requirements first (leverages Docker layer caching —
# dependencies won't reinstall unless requirements.txt changes)
COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ── Stage 4: Copy Project Files ───────────────────────────────────────────────
# Copy source code, data, and any pre-built chroma_db
COPY src/ ./src/
COPY data/ ./data/

# ── Stage 5: Build Vector Database ───────────────────────────────────────────
# Run the ingestion script at build time so the DB is ready when container starts
RUN python src/ingest.py

# ── Stage 6: Expose Port & Run App ───────────────────────────────────────────
# Streamlit's default port is 8501
EXPOSE 8501

# Health check: verify Streamlit is running
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

# Launch the Streamlit app on container start
CMD ["streamlit", "run", "src/app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]
