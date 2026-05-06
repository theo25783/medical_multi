"""
将知识图谱/百科检索结果转为一组有序 Document，供 RRF 第三路使用。
"""
from __future__ import annotations

from langchain_core.documents import Document

from app.kg_retrieval import SubgraphContext
from app.medical_corpus import format_corpus_block, load_corpus_by_disease


def _split_kg_blocks(kg_text: str) -> dict[str, str]:
    """将 kg_text 按「疾病：」分段，映射 疾病名 -> 该段原文。"""
    if not kg_text:
        return {}
    out: dict[str, str] = {}
    for block in kg_text.split("\n\n"):
        b = block.strip()
        if not b.startswith("疾病："):
            continue
        first = b.split("\n", 1)[0]
        name = first.replace("疾病：", "").strip()
        if name:
            out[name] = b
    return out


def graph_context_to_ranked_documents(
    ctx: SubgraphContext,
) -> list[Document]:
    """
    按 SubgraphContext.disease_names 顺序，每病一条 Document（图谱段 + 百科段）。
    与向量/BM25 的 Document 去重时依赖 page_content 哈希，故格式需稳定。
    """
    if not ctx.disease_names:
        return []
    kg_map = _split_kg_blocks(ctx.kg_text)
    corpus = load_corpus_by_disease()
    docs: list[Document] = []
    for name in ctx.disease_names:
        body: list[str] = []
        if name in kg_map:
            body.append(kg_map[name])
        cb = format_corpus_block([name], corpus)
        if cb:
            body.append(cb)
        if not body:
            continue
        text = "\n\n".join(body)
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": "graph",
                    "disease": name,
                    "rrf_channel": "neo4j_json",
                },
            )
        )
    return docs
