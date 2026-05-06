"""
RAG 生成：三路检索（向量 + BM25 + 图谱/百科）经 RRF 融合后拼上下文，再调 LLM。
支持流式：prepare_rag + LLM stream。
"""
from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from app.config import settings
from app.conversation_memory import apply_conversation_memory, history_block_for_prompt
from app.graph_documents import graph_context_to_ranked_documents
from app.kg_retrieval import SubgraphContext, retrieve_from_kg
from app.lexical_retrieval import retrieve_bm25, retrieve_vector
from app.neo4j_client import get_graph
from app.rrf import reciprocal_rank_fusion


def _build_prompt_from_subgraph(ctx: SubgraphContext) -> str:
    """无 RRF 命中时，沿用图谱 + 语料 或 多症状空资料说明。"""
    parts: list[str] = []
    if ctx.kg_text:
        parts.append("### 知识图谱（Neo4j）\n" + ctx.kg_text)
    if ctx.corpus_text:
        parts.append("### 疾病百科（medical.json）\n" + ctx.corpus_text)
    if parts:
        return "\n\n".join(parts)
    if len(ctx.stated_symptoms) >= 2:
        s = "、".join(ctx.stated_symptoms)
        return (
            f"（知识库未检索到能同时解释「{s}」的具体疾病条目。"
            "请勿列举资料中未出现的病名进行排除或诊断；"
            "可结合常识说明可能方向，并强调需面诊/检查，急症请急诊。）"
        )
    return "（未检索到明确相关知识，请据常识谨慎作答并说明依据不足。）"


def _format_fused_documents(docs: list[Document]) -> str:
    max_total = settings.fused_doc_max_chars
    out: list[str] = []
    used = 0
    for i, d in enumerate(docs, 1):
        ch = d.metadata.get("rrf_channel", "")
        src = d.metadata.get("source", "")
        label = f"{i}. [{src or 'doc'}"
        if ch:
            label += f"/{ch}"
        label += "]"
        block = f"### 检索片段 {label}\n{d.page_content}"
        if used + len(block) > max_total:
            remain = max_total - used
            if remain < 200:
                break
            block = block[:remain] + "…\n"
        out.append(block)
        used += len(block)
        if used >= max_total:
            break
    return "\n\n".join(out) if out else ""


def _build_final_context(
    user_query: str, ctx: SubgraphContext, fused: list[Document]
) -> str:
    if fused:
        return (
            "## 多路融合检索（向量相似度 + BM25 + 知识图谱/百科，经 RRF 重排）\n\n"
            + _format_fused_documents(fused)
        )
    return _build_prompt_from_subgraph(ctx)


def get_llm(temperature: float = 0.2) -> ChatOpenAI:
    if not settings.api_key or not settings.base_url:
        raise ValueError("请在 .env 配置 Api_Key 与 Base_Url。")
    return ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.api_key,
        base_url=settings.base_url,
        temperature=temperature,
    )


def _open_graph() -> object | None:
    try:
        return get_graph()
    except Exception:  # noqa: BLE001
        return None


_SYSTEM_TEXT = (
    "你是医疗信息助手。回答须与【检索资料】中的内容一致，并综合多路资料与【历史对话】做连贯表述；"
    "若用户本轮只问「吃什么药」「注意事项」等简短追问，须结合历史上文已讨论的疾病或主题作答，不要忽略上文。"
    "若资料中未出现某病名，不得当作可排除或典型表现来详述；多症状而资料无直接匹配时，不要罗列不相关病名。"
    "建议就医/急诊的表述要清晰。"
)


def _retrieval_query_for_search(
    user_query: str,
    history: list[dict[str, str]] | None,
    *,
    max_user_turns: int = 8,
    max_chars_per_message: int = 800,
    max_total_chars: int = 12000,
) -> str:
    """
    将历史中的用户问句与当前句拼成一段，供图检索与向量/BM25 使用，使「接着问」仍能命中上文疾病。
    不包含助手回复，避免噪声干扰关键词与嵌入。
    """
    q = user_query.strip()
    hist = history or []
    user_msgs: list[str] = []
    for h in hist:
        if h.get("role") != "user":
            continue
        c = (h.get("content") or "").strip()
        if not c:
            continue
        if len(c) > max_chars_per_message:
            c = c[:max_chars_per_message] + "…"
        user_msgs.append(c)
    user_msgs = user_msgs[-max_user_turns:]
    if not user_msgs:
        return q
    combined = "\n".join(user_msgs) + "\n" + q
    if len(combined) > max_total_chars:
        combined = "…" + combined[-(max_total_chars - 1) :]
    return combined


def prepare_rag(
    user_query: str,
    history: list[dict[str, str]] | None = None,
) -> tuple[list[BaseMessage], SubgraphContext]:
    """完成检索与消息拼装，供一次性生成或流式生成共用。"""
    k = settings.rrf_k_per_channel
    # 检索：仍用完整 client history 里的用户问句，避免「百日咳」等实体被压掉
    search_q = _retrieval_query_for_search(user_query, history)
    # Prompt：超 memory_max_rounds 轮则压缩早先，仅保留近端原文
    llm_mem = get_llm(0.08)
    recent, memory_summary, mem_note = apply_conversation_memory(history, llm_mem)
    hist = history_block_for_prompt(recent, memory_summary)
    ctx = retrieve_from_kg(_open_graph(), search_q, turn_query=user_query)
    vdocs = retrieve_vector(search_q, k)
    bdocs = retrieve_bm25(search_q, k)
    gdocs = graph_context_to_ranked_documents(ctx)[:k]
    ctx.fusion_info = (
        f"vec={len(vdocs)} bm25={len(bdocs)} graph={len(gdocs)} "
        f"rrf_k={settings.rrf_fusion_k} top_n={settings.rrf_top_n}"
    )
    fused = reciprocal_rank_fusion(
        [vdocs, bdocs, gdocs],
        k=settings.rrf_fusion_k,
        top_n=settings.rrf_top_n,
    )
    ctx.fusion_info += f" -> rrf_merged={len(fused)} | {mem_note}"
    ctx.memory_info = mem_note
    context = _build_final_context(user_query, ctx, fused)
    system = SystemMessage(content=_SYSTEM_TEXT)
    human = HumanMessage(
        content=(
            f"历史对话：\n{hist}\n\n"
            f"【检索资料】\n{context}\n\n"
            f"问题：{user_query}\n\n请用清晰中文回答。"
        )
    )
    return [system, human], ctx


def run_rag(
    user_query: str,
    history: list[dict[str, str]] | None = None,
) -> tuple[str, SubgraphContext]:
    messages, ctx = prepare_rag(user_query, history)
    msg = get_llm().invoke(messages)
    return (msg.content or "").strip(), ctx


def context_to_stream_meta(ctx: SubgraphContext) -> dict[str, Any]:
    """供 NDJSON 首行随流传给前端的可序列化元数据。"""
    return {
        "disease_names": ctx.disease_names,
        "stated_symptoms": ctx.stated_symptoms,
        "kg_text": (ctx.kg_text or "")[:8000],
        "fusion_info": ctx.fusion_info,
        "cypher_debug": ctx.cypher_debug,
        "memory_info": ctx.memory_info,
    }


def iter_text_stream(messages: list[BaseMessage]) -> Iterator[str]:
    """对已完成检索的消息列表做流式生成（避免重复 prepare_rag）。"""
    for chunk in get_llm().stream(messages):
        t = chunk.content
        if t:
            yield t
