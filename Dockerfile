# Hugging Face Spaces (Docker SDK) image for the Legal Aid RAG Agent.
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

# Spaces runs the container as uid 1000. Create that user up front so the
# HuggingFace cache lands somewhere writable at runtime.
RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    PATH=/home/user/.local/bin:$PATH

WORKDIR /app

# CPU-only torch first: sentence-transformers would otherwise pull the CUDA
# build and add roughly 2GB to an image that never sees a GPU.
RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    torch

COPY --chown=user:user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

USER user

# Bake both models into the image. Without this, the first request after every
# cold start pays a ~130MB + ~90MB download before it can answer.
RUN python -c "\
from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); \
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

COPY --chown=user:user src/ ./src/

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

CMD ["streamlit", "run", "src/streamlit_app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
