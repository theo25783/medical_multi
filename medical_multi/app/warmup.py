"""
启动预热：在首条用户请求前预加载 FAISS、Ollama 嵌入、BM25、Neo4j 与 LLM 客户端，缩短冷启动时延。
"""
from __future__ import annotations

import logging

from app.config import settings

log = logging.getLogger(__name__)


def warmup_cold_stores() -> None:
    if not settings.warmup_on_startup:
        return

    # 1) 向量 + BM25（会拉 FAISS、OllamaEmbeddings、jieba+BM25）
    try:
        from app.lexical_retrieval import retrieve_bm25, retrieve_vector

        retrieve_vector("热启动", 1)
        retrieve_bm25("热启动", 1)
    except Exception as e:  # noqa: BLE001
        log.warning("lexical warm-up skipped: %s", e)

    # 2) Neo4j
    try:
        from app.neo4j_client import get_graph

        get_graph().run("RETURN 1 AS n LIMIT 1")
    except Exception as e:  # noqa: BLE001
        log.warning("neo4j warm-up skipped: %s", e)

    # 3) LLM 客户端（仅构造，不发起对话）
    try:
        from app.rag_service import get_llm

        get_llm()
    except Exception as e:  # noqa: BLE001
        log.warning("llm config warm-up skipped: %s", e)
