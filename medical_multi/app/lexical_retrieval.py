"""
向量相似度（FAISS）与 BM25 关键词检索，共用同一批文档与嵌入模型。
FAISS 未构建时返回空列表，不阻塞图检索与 RAG。
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings

from app.config import settings

_bm25: BM25Retriever | None = None


@lru_cache
def get_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(
        model=settings.ollama_embed_model,
        base_url=settings.ollama_base_url,
    )


def _faiss_ready() -> bool:
    p = settings.faiss_dir
    if not p.is_dir():
        return False
    if (p / "index.pkl").is_file() or (p / "index.faiss").is_file():
        return True
    return any(p.glob("*.faiss"))


_faiss_store: FAISS | None = None
_faiss_load_tried: bool = False


def _load_faiss() -> FAISS | None:
    global _faiss_store, _faiss_load_tried
    if _faiss_load_tried:
        return _faiss_store
    _faiss_load_tried = True
    if not _faiss_ready():
        return None
    try:
        _faiss_store = FAISS.load_local(
            str(settings.faiss_dir),
            get_embeddings(),
            allow_dangerous_deserialization=True,
        )
    except Exception:  # noqa: BLE001
        _faiss_store = None
    return _faiss_store


def _get_bm25() -> BM25Retriever | None:
    global _bm25
    if _bm25 is not None:
        return _bm25
    store = _load_faiss()
    if store is None:
        return None
    try:
        import jieba

        def _preprocess(text: str) -> list[str]:
            return list(jieba.cut(text))

        docs: list[Document] = list(store.docstore._dict.values())  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        return None
    if not docs:
        return None
    _bm25 = BM25Retriever.from_documents(
        docs,
        preprocess_func=_preprocess,  # type: arg-type
    )
    return _bm25


def retrieve_vector(query: str, k: int) -> list[Document]:
    store = _load_faiss()
    if store is None:
        return []
    return store.similarity_search(query, k=k)


def retrieve_bm25(query: str, k: int) -> list[Document]:
    r = _get_bm25()
    if r is None:
        return []
    r.k = k
    try:
        return r.invoke(query)
    except Exception:  # noqa: BLE001
        return []


def lexical_index_status() -> dict[str, Any]:
    return {
        "faiss_path": str(settings.faiss_dir),
        "ollama": f"{settings.ollama_base_url} / {settings.ollama_embed_model}",
        "faiss_loaded": _load_faiss() is not None,
    }
