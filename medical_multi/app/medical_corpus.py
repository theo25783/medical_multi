"""
行式 medical.json 语料：提供简介/病因等长文本（图谱里未存时由此补全 RAG 上下文）。
"""
import json
from functools import lru_cache
from pathlib import Path
from typing import Any


def _truncate(text: str | None, max_len: int) -> str:
    if not text:
        return ""
    t = str(text).strip()
    return t if len(t) <= max_len else t[:max_len] + "…"


@lru_cache
def _load_corpus(path_str: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with open(Path(path_str), "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            name = row.get("name")
            if not name:
                continue
            out[name] = {
                "desc": _truncate(row.get("desc"), 2000),
                "cause": _truncate(row.get("cause"), 2000),
                "prevent": _truncate(row.get("prevent"), 1000),
                "cure_department": row.get("cure_department") or [],
                "cure_way": row.get("cure_way") or [],
                "check": row.get("check") or [],
            }
    return out


def load_corpus_by_disease() -> dict[str, dict[str, Any]]:
    from app.config import settings

    return _load_corpus(str(settings.medical_json_path.resolve()))


def format_corpus_block(
    names: list[str], corpus: dict[str, dict[str, Any]]
) -> str:
    """将若干疾病在语料中的字段拼成一段可喂给 LLM 的纯文本。"""
    parts: list[str] = []
    for n in names:
        c = corpus.get(n)
        if not c:
            continue
        sec = [f"【{n}】"]
        if c.get("desc"):
            sec.append(f"简介：{c['desc']}")
        if c.get("cause"):
            sec.append(f"病因：{c['cause']}")
        if c.get("prevent"):
            sec.append(f"预防：{c['prevent']}")
        if c.get("cure_department"):
            sec.append(f"就诊科室：{', '.join(c['cure_department'][:6])}")
        if c.get("cure_way"):
            sec.append(f"治疗：{', '.join(c['cure_way'][:6])}")
        if c.get("check"):
            sec.append(f"相关检查：{', '.join(c['check'][:8])}")
        parts.append("\n".join(sec))
    return "\n\n".join(parts)
