#!/bin/sh
# Arranca o Ollama embutido (se for o Ollama a usar) e depois o comando pedido.
set -e

url="${OLLAMA_BASE_URL:-http://127.0.0.1:11434}"
case "$url" in
    *://127.0.0.1*|*://localhost*)
        echo "A iniciar o Ollama embutido..."
        ollama serve >/tmp/ollama.log 2>&1 &
        for _ in $(seq 1 60); do
            if ollama list >/dev/null 2>&1; then break; fi
            sleep 1
        done
        ollama list >/dev/null 2>&1 || { echo "O Ollama não arrancou:"; cat /tmp/ollama.log; exit 1; }
        ;;
    *)
        echo "A usar o Ollama externo em $url"
        ;;
esac

if [ -d /app/.env ]; then
    echo "ERRO: ficheiros_setup/.env não existe (o Docker criou uma pasta no seu lugar)." >&2
    echo "Apagar essa pasta, colocar o ficheiro .env recebido em ficheiros_setup/ e voltar a arrancar." >&2
    exit 1
fi

if [ ! -e /app/.env ] && [ -z "${QDRANT_URL:-}" ] && [ -z "${QDRANT_LOCAL_PATH:-}" ]; then
    echo "Aviso: sem /app/.env nem QDRANT_URL. Os modos RAG não vão ligar ao Qdrant." >&2
fi

exec "$@"
