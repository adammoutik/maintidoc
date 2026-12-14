FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    HF_HUB_DISABLE_XET=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 curl && \
    rm -rf /var/lib/apt/lists/*

# Installer PyTorch CPU en premier pour éviter les ~2.5 Go de bibliothèques CUDA
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch

COPY pyproject.toml README.md ./
RUN mkdir -p src/maintidoc && touch src/maintidoc/__init__.py && \
    pip install --no-cache-dir .

COPY src ./src
COPY prompts ./prompts
COPY scripts ./scripts
COPY .streamlit ./.streamlit
COPY app.py ./

RUN pip install --no-cache-dir --no-deps .

EXPOSE 8000 8501

CMD ["uvicorn", "maintidoc.api.server:app", "--host", "0.0.0.0", "--port", "8000"]
