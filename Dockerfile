# One image for every service (MCP servers, API, UI); docker-compose picks the command.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/data/hf

WORKDIR /app

# INSTALL_EMBEDDINGS=false builds a ~1 GB lighter image without PyTorch
# (then set EMBEDDING_BACKEND=hash; retrieval quality is lower).
ARG INSTALL_EMBEDDINGS=true
# CPU-only PyTorch keeps the image ~2 GB smaller than the default CUDA build.
RUN if [ "$INSTALL_EMBEDDINGS" = "true" ]; then \
      pip install --index-url https://download.pytorch.org/whl/cpu torch; \
    fi

COPY pyproject.toml README.md ./
COPY src ./src
RUN if [ "$INSTALL_EMBEDDINGS" = "true" ]; then pip install ".[rag,ui,voice]"; else pip install ".[ui,voice]"; fi

COPY frontend ./frontend
COPY .streamlit ./.streamlit

# Optional: bake the embedding model into the image (otherwise it downloads on first use).
ARG PRELOAD_EMBEDDINGS=false
RUN if [ "$PRELOAD_EMBEDDINGS" = "true" ]; then \
      python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"; \
    fi

RUN useradd --create-home app && mkdir -p /app/data && chown -R app /app
USER app

EXPOSE 8000 8501 8101 8102 8103 8104 8105 8106
CMD ["ra-api"]
