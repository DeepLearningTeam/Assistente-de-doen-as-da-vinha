"""Condições experimentais sobre a configuração comum do assistente."""
from src.config import MODOS, carregar_config as carregar_config_app

from . import PASTA_ESTUDO

EXPERIENCIAS = {**MODOS, "llm_rag_sem_limiar": "LLM + RAG sem limiar"}


def carregar_config(modo="llm_cnn_rag", **alteracoes):
    if modo == "llm_rag_sem_limiar":
        ficheiro = PASTA_ESTUDO / "configs/llm_rag_sem_limiar.yaml"
        return carregar_config_app("llm_cnn_rag", ficheiro_modo=ficheiro, **alteracoes)
    return carregar_config_app(modo, **alteracoes)
