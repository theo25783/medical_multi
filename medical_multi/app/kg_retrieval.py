"""
知识检索：Cypher 查 Neo4j 子图 + 按疾病名从 medical.json 取百科段落。
无图连接或查不到时用语料做名称匹配兜底（见 retrieve_from_kg）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from py2neo import Graph

from app.medical_corpus import format_corpus_block, load_corpus_by_disease

# 关系与 gz_build_kg.py 中 write_edges 一致
_CYPHER_BY_DISEASE = """
MATCH (d:疾病)
WHERE d.name = $name OR d.name CONTAINS $name
OPTIONAL MATCH (d)-[:has_symptom]->(s:症状)
OPTIONAL MATCH (d)-[:recommand_drug]->(drug:药品)
OPTIONAL MATCH (d)-[:do_eat]->(f1:食物)
OPTIONAL MATCH (d)-[:not_eat]->(f2:食物)
WITH d,
     collect(DISTINCT s.name) AS symptoms,
     collect(DISTINCT drug.name) AS drugs,
     collect(DISTINCT f1.name) AS do_eat,
     collect(DISTINCT f2.name) AS not_eat
RETURN d.name AS disease, symptoms, drugs, do_eat, not_eat
"""

_CYPHER_BY_SYMPTOM = """
MATCH (d:疾病)-[:has_symptom]->(s:症状)
WHERE s.name = $name OR s.name CONTAINS $name
OPTIONAL MATCH (d)-[:has_symptom]->(s2:症状)
OPTIONAL MATCH (d)-[:recommand_drug]->(drug:药品)
OPTIONAL MATCH (d)-[:do_eat]->(f1:食物)
OPTIONAL MATCH (d)-[:not_eat]->(f2:食物)
WITH d,
     collect(DISTINCT s2.name) AS symptoms,
     collect(DISTINCT drug.name) AS drugs,
     collect(DISTINCT f1.name) AS do_eat,
     collect(DISTINCT f2.name) AS not_eat
RETURN d.name AS disease, symptoms, drugs, do_eat, not_eat
"""


# 在问句中识别「自述症状/体征」（子串，长词优先，避免与检索关键词重复维护）
# 多症状时：仅保留在「疾病名+图谱症状列」中至少命中 2 项的记录，减少「只沾边头痛名」的误召
_STATED_FRAGMENTS: tuple[str, ...] = tuple(
    sorted(
        (
            "呼吸困难",
            "意识障碍",
            "肌肉酸痛",
            "颈项强直",
            "发热",
            "头痛",
            "咳嗽",
            "咳痰",
            "咳血",
            "恶心",
            "呕吐",
            "腹泻",
            "便秘",
            "腹痛",
            "腹胀",
            "胸痛",
            "胸闷",
            "心悸",
            "乏力",
            "头晕",
            "眩晕",
            "失眠",
            "耳鸣",
            "鼻塞",
            "流涕",
            "咽痛",
            "关节痛",
            "腰痛",
            "皮疹",
            "水肿",
            "黄疸",
            "抽搐",
            "惊厥",
            "寒战",
            "盗汗",
            "多饮",
            "多尿",
            "便血",
            "尿频",
            "尿急",
            "尿痛",
            "紫绀",
            "咯血",
        ),
        key=len,
        reverse=True,
    )
)


def _stated_symptoms_in_query(user_query: str) -> list[str]:
    """从用户问句中抽出可能出现的症状词（子串包含即计）。"""
    return [f for f in _STATED_FRAGMENTS if f in user_query]


def _row_symptom_score(row: dict[str, Any], stated: list[str]) -> int:
    """患者自述词在【疾病名+图谱症状】中出现的个数。"""
    if not stated:
        return 0
    dname = row.get("disease") or ""
    sym = "".join((row.get("symptoms") or []) or [])
    blob = dname + sym
    return sum(1 for s in stated if s in blob)


def _filter_and_rank_rows(
    rows: list[dict[str, Any]],
    stated: list[str],
    max_diseases: int,
) -> list[dict[str, Any]]:
    """
    多症状时：只保留在图谱中「疾病+症状列」能解释至少 2 个自述词的行；避免仅名称含某词。
    单症状时：按命中数降序，截断到 max_diseases。
    """
    if not rows:
        return []
    if not stated:
        return rows[:max_diseases]
    if len(stated) >= 2:
        good = [r for r in rows if _row_symptom_score(r, stated) >= 2]
        good.sort(key=lambda r: _row_symptom_score(r, stated), reverse=True)
        return good[:max_diseases]
    scored = sorted(
        rows,
        key=lambda r: _row_symptom_score(r, stated),
        reverse=True,
    )
    return scored[:max_diseases]


@dataclass
class SubgraphContext:
    """一次检索的汇总，供 API 与 RAG 拼 Prompt。"""

    disease_names: list[str] = field(default_factory=list)
    kg_text: str = ""  # 图谱子图转写
    corpus_text: str = ""  # 百科段落
    cypher_debug: str = ""  # 调试用
    stated_symptoms: list[str] = field(default_factory=list)  # 从问句抽到的症状
    fusion_info: str = ""  # 向量/BM25/图 + RRF 路数与条数
    memory_info: str = ""  # 多轮：是否压缩了更早历史


def _query_keywords(user_query: str) -> list[str]:
    """简单拆问句，得到若干用于 CONTAINS 的片段（不依赖分词库）。"""
    q = re.sub(r"[\s,，。！？!?:；;、]", " ", user_query.strip())
    for w in (
        "什么", "怎么", "哪些", "如何", "是否", "可以", "治疗", "症状", "疾病", "吃",
        "有", "吗", "的", "了", "是", "和", "与",
    ):
        q = q.replace(w, " ")
    parts = [p for p in re.split(r"\s+", q) if len(p) >= 2]
    seen: set[str] = set()
    out: list[str] = []
    for p in parts:
        if p not in seen:
            seen.add(p)
            out.append(p)
    if len(user_query) <= 32 and user_query.strip() not in seen:
        out.insert(0, user_query.strip()[:24])
    return out[:8]


def _rows_to_kg_text(rows: list[dict[str, Any]]) -> tuple[list[str], str]:
    """查询结果行 → 疾病名列表 + 可读多段文字。"""
    names: list[str] = []
    blocks: list[str] = []
    seen: set[str] = set()
    for r in rows:
        dname = r.get("disease")
        if not dname or dname in seen:
            continue
        seen.add(dname)
        names.append(dname)
        sym = [x for x in (r.get("symptoms") or []) if x]
        drugs = [x for x in (r.get("drugs") or []) if x]
        do_eat = [x for x in (r.get("do_eat") or []) if x]
        not_eat = [x for x in (r.get("not_eat") or []) if x]
        bl = [f"疾病：{dname}"]
        if sym:
            bl.append("相关症状：" + "、".join(sym[:40]))
        if drugs:
            bl.append("相关药品：" + "、".join(drugs[:30]))
        if do_eat:
            bl.append("宜食：" + "、".join(do_eat[:25]))
        if not_eat:
            bl.append("忌食：" + "、".join(not_eat[:25]))
        blocks.append("\n".join(bl))
    return names, "\n\n".join(blocks)


def _cypher_hits(graph: Graph, keyword: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cypher, params in (
        (_CYPHER_BY_DISEASE, {"name": keyword}),
        (_CYPHER_BY_SYMPTOM, {"name": keyword}),
    ):
        for rec in graph.run(cypher, **params):
            rows.append(dict(rec))
    return rows


def _fallback_names_from_corpus(
    user_query: str, limit: int, corpus: dict[str, Any]
) -> list[str]:
    """图无命中时：问句/片段与语料中疾病名做包含匹配。"""
    if not corpus:
        return []
    q = user_query.strip()
    hit: list[str] = []
    for name in corpus:
        if name in q or (len(q) >= 2 and q in name):
            hit.append(name)
    for g in _query_keywords(user_query):
        if len(g) < 2:
            continue
        for name in corpus:
            if g in name and name not in hit:
                hit.append(name)
    return hit[:limit]


def retrieve_from_kg(
    graph: Graph | None,
    search_query: str,
    max_diseases: int = 5,
    *,
    turn_query: str | None = None,
) -> SubgraphContext:
    """
    search_query: 用于关键词 / 图 / 语料名匹配，可含多轮用户上文（与「当前原句」拼接），以支持「还要吃什么药」类追问。
    turn_query: 仅当前轮用户原句；用于自述症状词与多症状筛选。缺省则与 search_query 相同。
    """
    sq = search_query.strip()
    tq = (turn_query or search_query).strip()

    debug: list[str] = []
    rows_raw: list[dict[str, Any]] = []

    if graph is None:
        debug.append("neo4j 未连接")
    else:
        try:
            for kw in _query_keywords(sq):
                if not kw:
                    continue
                part = _cypher_hits(graph, kw)
                if part:
                    rows_raw.extend(part)
                    debug.append(f"kw='{kw}' -> {len(part)}")
        except Exception as e:  # noqa: BLE001
            debug.append(f"neo4j 失败: {e!s}")
            rows_raw = []

    by_d: dict[str, dict] = {}
    for r in rows_raw:
        d = r.get("disease")
        if d and d not in by_d:
            by_d[d] = r

    # 多症状判定只看「当前轮」，避免把上几轮症状与本轮短追问绑死
    stated = _stated_symptoms_in_query(tq)
    corpus = load_corpus_by_disease()

    # 候选行 → 按与自述症状的匹配度筛选/排序（多症状时至少 2 项，避免只命中「xx头痛」病名）
    rows_cand = list(by_d.values())
    rows_use = _filter_and_rank_rows(rows_cand, stated, max_diseases)

    multi = len(stated) >= 2
    if not rows_use and not multi:
        fb = _fallback_names_from_corpus(sq, max_diseases, corpus)
        if fb:
            debug.append("语料名兜底: " + "、".join(fb))
        rows_use = [
            {
                "disease": n,
                "symptoms": [],
                "drugs": [],
                "do_eat": [],
                "not_eat": [],
            }
            for n in fb
        ]
    elif not rows_use and multi:
        debug.append(
            f"多症状{('、').join(stated)}：图谱中未同时满足匹配，已不用病名误配（未用语料名兜底）"
        )

    d_names, kg_text = _rows_to_kg_text(rows_use)
    corpus_text = format_corpus_block(d_names, corpus)

    # 前序无结果时：用截断问句再查一遍，并同样做症状层筛选
    if (
        not d_names
        and not kg_text
        and not corpus_text
        and graph is not None
    ):
        tail = re.sub(r"[\s,，。！？!?:；;、]", "", sq)[:20]
        if tail:
            try:
                extra = _cypher_hits(graph, tail)
                by_t: dict[str, dict] = {}
                for r in extra:
                    d = r.get("disease")
                    if d and d not in by_t:
                        by_t[d] = r
                rows2 = _filter_and_rank_rows(list(by_t.values()), stated, max_diseases)
                d_names, kg_text = _rows_to_kg_text(rows2)
                corpus_text = format_corpus_block(d_names, corpus)
            except Exception:  # noqa: BLE001
                pass

    if graph is None and multi and not d_names and not kg_text and not corpus_text:
        debug.append("无 Neo4j：多症状问句不用语料名宽松匹配")

    return SubgraphContext(
        disease_names=d_names,
        kg_text=kg_text,
        corpus_text=corpus_text,
        cypher_debug="; ".join(debug),
        stated_symptoms=stated,
    )
