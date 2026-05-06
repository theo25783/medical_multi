"""
从 data/medical.json 构建 FAISS 向量库，
并供 BM25 使用同一批 Document。

分批调用嵌入，每批输出进度，避免「卡住无输出」的错觉。

  python build_faiss_medical.py
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings(
    "ignore",
    message=".*urllib3.*|.*charset.*|.*supported version.*",
)

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.chdir(_ROOT)

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

from app.config import settings

# 每批条数：过小则请求频繁，过大则单批慢、难见进度
BATCH_SIZE = 64


def _log(msg: str) -> None:
    print(msg, flush=True)


def _truncate(s: str | None, n: int) -> str:
    if not s:
        return ""
    s = str(s).strip()
    return s if len(s) <= n else s[:n] + "…"


def json_line_to_doc(row: dict) -> Document | None:
    name = row.get("name")
    if not name:
        return None
    parts = [f"疾病：{name}"]
    if row.get("desc"):
        parts.append("简介：" + _truncate(row.get("desc"), 1800))
    sy = row.get("symptom") or []
    if sy:
        parts.append("症状：" + "、".join(sy[:40]))
    if row.get("cause"):
        parts.append("病因摘要：" + _truncate(row.get("cause"), 900))
    if row.get("prevent"):
        parts.append("预防：" + _truncate(row.get("prevent"), 500))
    return Document(
        page_content="\n".join(parts),
        metadata={"disease": name, "source": "medical_json"},
    )


def main() -> None:
    path = settings.medical_json_path
    if not path.is_file():
        _log(f"未找到语料: {path}")
        sys.exit(1)

    _log("正在读取 JSON 行…")
    docs: list[Document] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json_line_to_doc(json.loads(line))
            if d:
                docs.append(d)

    n = len(docs)
    _log(f"已解析文档数: {n}")
    if not n:
        sys.exit(1)

    base = settings.ollama_base_url
    model = settings.ollama_embed_model
    _log(
        f"准备使用 Ollama 嵌入: 模型={model!r} 地址={base!r}。"
        f" 将分 {BATCH_SIZE} 条/批 写入，共约 {(n + BATCH_SIZE - 1) // BATCH_SIZE} 批（本地 CPU/GPU 编码可能较慢，请稍候）."
    )

    emb = OllamaEmbeddings(
        model=settings.ollama_embed_model,
        base_url=settings.ollama_base_url,
    )

    _log("正在探测 Ollama 嵌入接口（单条短文本试算）…")
    tprobe = time.perf_counter()
    try:
        _ = emb.embed_query("健康")
    except Exception as e:  # noqa: BLE001
        _log(f"Ollama 嵌入失败，请检查服务是否已启动、模型已拉取: {e!s}")
        sys.exit(1)
    _log(f"探测成功，试算耗时 {time.perf_counter() - tprobe:.2f}s。开始全量建库…")

    batches: list[list[Document]] = [
        docs[i : i + BATCH_SIZE] for i in range(0, n, BATCH_SIZE)
    ]
    nb = len(batches)
    out_dir = settings.faiss_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    store: FAISS | None = None
    t0_all = time.perf_counter()
    for bi, batch in enumerate(batches, start=1):
        t0 = time.perf_counter()
        if store is None:
            _log(f"  第 {bi}/{nb} 批: 正在创建索引并嵌入 {len(batch)} 条…")
            store = FAISS.from_documents(batch, emb)
        else:
            _log(f"  第 {bi}/{nb} 批: 正在 add_documents 嵌入 {len(batch)} 条…")
            store.add_documents(batch)
        dt = time.perf_counter() - t0
        done = min(bi * BATCH_SIZE, n)
        elapsed = time.perf_counter() - t0_all
        avg = elapsed / bi
        eta = avg * (nb - bi) if bi < nb else 0.0
        _log(
            f"  第 {bi}/{nb} 批完成，本批 {dt:.1f}s，"
            f"累计 {done}/{n} 条"
            + (f"，按当前均速粗估剩余约 {eta / 60:.1f} 分钟" if eta > 30 else "")
        )

    if store is None:
        _log("错误: 无向量库对象")
        sys.exit(1)

    _log(f"正在 save_local 落盘: {out_dir} …")
    t_save = time.perf_counter()
    store.save_local(str(out_dir))
    _log(f"落盘完成，耗时 {time.perf_counter() - t_save:.1f}s")

    total_s = time.perf_counter() - t0_all
    _log(f"FAISS 已写入: {out_dir}，嵌入+建库总耗时约 {total_s / 60:.1f} 分钟")
    if hasattr(store, "index") and hasattr(store.index, "ntotal"):
        _log(f"索引中向量数: {store.index.ntotal}")


if __name__ == "__main__":
    main()
