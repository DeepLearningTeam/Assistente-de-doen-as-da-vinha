# Assistente da Vinha — imagem completa (Python 3.14 + Ollama + modelos + CNN).
#
# Construir (com resnet50_seed1.keras[.zip] em ficheiros_setup/):
#   docker build -t assistente-vinha .
# Executar (credenciais do Qdrant montadas, nunca copiadas para a imagem):
#   docker run --rm -p 7860:7860 \
#     -v ./ficheiros_setup/.env:/app/.env:ro \
#     -v assistente-chats:/app/data/chats \
#     assistente-vinha
# Abrir http://localhost:7860

ARG OLLAMA_VERSION=0.40.21

FROM ollama/ollama:${OLLAMA_VERSION} AS ollama

FROM python:3.14-slim

# Dependências de sistema: OpenCV (RapidOCR), Tesseract em português (ingestão --ocr por).
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 tesseract-ocr tesseract-ocr-por ca-certificates \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    KERAS_BACKEND=tensorflow \
    TF_CPP_MIN_LOG_LEVEL=2 \
    OLLAMA_MODELS=/opt/ollama/models \
    OLLAMA_BASE_URL=http://127.0.0.1:11434 \
    HF_HOME=/opt/hf \
    FASTEMBED_CACHE_PATH=/opt/fastembed \
    TESSDATA_PREFIX=/usr/share/tesseract-ocr/5/tessdata \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860

# 1) Ollama e modelos de linguagem (camada pesada, raramente muda).
COPY --from=ollama /usr/bin/ollama /usr/bin/ollama
COPY --from=ollama /usr/lib/ollama /usr/lib/ollama
RUN ollama serve >/tmp/ollama.log 2>&1 & \
    for _ in $(seq 1 60); do ollama list >/dev/null 2>&1 && break; sleep 1; done; \
    ollama pull qwen3:1.7b-q4_K_M && \
    ollama pull qwen2.5vl:3b-q4_K_M && \
    ollama list

WORKDIR /app

# 2) Dependências Python. Torch CPU primeiro, para evitar os wheels CUDA (vários GB).
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 && \
    pip install -r requirements.txt

# 3) Modelos de recuperação (bge-m3, reranker e BM25) descarregados na construção.
RUN python -c "\
from sentence_transformers import SentenceTransformer, CrossEncoder; \
from fastembed import SparseTextEmbedding; \
SentenceTransformer('BAAI/bge-m3'); \
CrossEncoder('BAAI/bge-reranker-v2-m3', max_length=512); \
SparseTextEmbedding('Qdrant/bm25', language='portuguese')"
# A aplicação passa a funcionar sem descargas do Hugging Face em execução.
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# 4) Código do projeto e modelo da CNN.
COPY . .
RUN set -e; \
    origem=ficheiros_setup/resnet50_seed1.keras; \
    [ -f "$origem" ] || origem="$origem.zip"; \
    if [ ! -f "$origem" ]; then \
        echo "ERRO: falta ficheiros_setup/resnet50_seed1.keras(.zip). Ver README, secção 3.1." >&2; exit 1; \
    fi; \
    if ! python -c "import sys, zipfile; sys.exit(not zipfile.is_zipfile(sys.argv[1]))" "$origem"; then \
        echo "ERRO: $origem está vazio ou corrompido ($(stat -c %s "$origem") bytes). Descarregar de novo do Google Drive." >&2; exit 1; \
    fi; \
    mv "$origem" data/modelo_keras_cnn/resnet50_seed1.keras; \
    rm -f ficheiros_setup/resnet50_seed1.keras*; \
    mkdir -p data/chats data/verificacoes data/docs; \
    chmod +x docker/entrypoint.sh

EXPOSE 7860
VOLUME ["/app/data/chats"]

ENTRYPOINT ["/app/docker/entrypoint.sh"]
CMD ["python", "-m", "app.app"]
