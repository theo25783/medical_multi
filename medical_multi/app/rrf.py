"""
倒数排序融合（RRF）：多路「有序文档列表」合并为单一路排序表。
"""
from __future__ import annotations

from hashlib import sha256

from langchain_core.documents import Document


def reciprocal_rank_fusion(
    rank_lists: list[list[Document]],
    *,
    k: int = 60,
    top_n: int = 10,
) -> list[Document]:
    """
    对每路列表，位置 rank 的文档得分 += 1/(k+rank)。同篇文档在各路出现则分数累加，最后按分降序。
    """
    rank_lists = [rl for rl in rank_lists if rl]
    if not rank_lists:
        return []

    fused_scores: dict[str, float] = {}
    unique_by_hash: dict[str, Document] = {}

    for doc_list in rank_lists:
        for rank, doc in enumerate(doc_list):
            key = sha256(doc.page_content.encode("utf-8")).hexdigest()
            unique_by_hash[key] = doc
            fused_scores[key] = fused_scores.get(key, 0) + 1.0 / (k + rank)

    ordered = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
    return [unique_by_hash[h] for h, _ in ordered[:top_n]]
