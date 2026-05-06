"""
多轮对话窗口：仅保留最近 N 个问答对的原文，更早的轮次用 LLM 压成短摘要，避免上下文过长。

检索侧仍使用全量 client history（在 rag_service 的 _retrieval_query_for_search 中），
此处只影响「历史对话：」里写给回答模型的部分。
"""
from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from app.config import settings

_log = logging.getLogger(__name__)


def _split_recent_and_older(
    history: list[dict[str, str]] | None,
    max_rounds: int,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """
    一轮 = 一条 user + 一条 assistant（2 条消息）。
    若 history 中角色不完全成对，仍按条数从尾部截取 max_rounds*2 条为「近端」。
    """
    h = [x for x in (history or []) if isinstance(x, dict)]
    max_n = max(1, max_rounds) * 2
    if len(h) <= max_n:
        return h, []
    return h[-max_n:], h[:-max_n]


def _format_for_compress(messages: list[dict[str, str]], cap: int) -> str:
    parts: list[str] = []
    for i, m in enumerate(messages, 1):
        role = m.get("role", "?")
        c = (m.get("content") or "").strip()
        if len(c) > 4000:
            c = c[:4000] + "…"
        parts.append(f"[{i}] {role}：\n{c}")
    text = "\n\n".join(parts)
    if len(text) > cap:
        return "…" + text[-(cap - 1) :]
    return text


def _compress_older(older: list[dict[str, str]], llm: ChatOpenAI) -> str:
    if not older:
        return ""
    text = _format_for_compress(older, settings.memory_compress_max_in_chars)
    msg = HumanMessage(
        content=(
            "将下列多轮医疗问答（时间较早的片段）压缩为 400~700 字以内的中文要点。必须保留："
            "具体疾病名、症状、用户关心的用药/检查/注意事项等事实。不要编造新诊断，不要复述全文。"
            "可省略客套、重复。只输出压缩正文，不要标题。\n\n"
            f"----\n{text}\n----"
        )
    )
    out = llm.invoke([msg])
    s = (out.content or "").strip()
    if len(s) > 5000:
        s = s[:5000] + "…"
    return s


def apply_conversation_memory(
    history: list[dict[str, str]] | None,
    llm: ChatOpenAI,
) -> tuple[list[dict[str, str]], str | None, str]:
    """
    返回 (供写入 Prompt 的「近 N 轮」原样条, 早先多轮的压缩文或 None, 给人看的短说明)
    """
    max_r = settings.memory_max_rounds
    recent, older = _split_recent_and_older(history, max_r)
    if not older:
        return recent, None, "近端保留全文"
    try:
        summary = _compress_older(older, llm)
        note = f"已用模型压缩早先{len(older)}条，保留近{len(recent)}条原文"
        return recent, (summary or None), note
    except Exception as e:  # noqa: BLE001
        _log.warning("对话压缩失败: %s", e)
        return recent, None, f"压缩失败，仅用近{len(recent)}条: {e!s}"


def history_block_for_prompt(
    recent: list[dict[str, str]],
    memory_summary: str | None,
) -> str:
    """供 HumanMessage 中「历史对话：」整段使用。"""
    recent_lines: list[str] = []
    for m in recent:
        recent_lines.append(
            f"{m.get('role', 'user')}: {m.get('content', '')}"
        )
    recent_str = "\n".join(recent_lines) if recent_lines else "（无）"
    if not memory_summary:
        return recent_str if recent_str != "（无）" else "（无）"
    return (
        f"前情压缩（{settings.memory_max_rounds} 轮之前对话的要点，非逐字原话）：\n"
        f"{memory_summary}\n\n"
        f"近 {settings.memory_max_rounds} 轮内原话：\n{recent_str}"
    )
