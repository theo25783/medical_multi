"""
FastAPI：健康检查、静态首页、/api/chat 对话。
运行：uvicorn app.main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.config import settings
from app.lexical_retrieval import lexical_index_status
from app.warmup import warmup_cold_stores
from app.rag_service import (
    context_to_stream_meta,
    get_llm,
    iter_text_stream,
    prepare_rag,
    run_rag,
)

@asynccontextmanager
async def _lifespan(_: FastAPI):
    if settings.warmup_on_startup:
        await asyncio.to_thread(warmup_cold_stores)
    yield


app = FastAPI(title="Medical Neo4j RAG", version="1.0.0", lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    query: str = Field(min_length=1)
    history: list[dict[str, str]] = Field(default_factory=list)


class ChatResponse(BaseModel):
    answer: str
    disease_names: list[str] = []
    stated_symptoms: list[str] = []  # 从问句识别到的症状词，便于排错
    kg_text: str = ""
    fusion_info: str = ""  # 向量/BM25/图 路数与 RRF 结果条数
    memory_info: str = ""  # 多轮：是否对更早历史做了压缩
    cypher_debug: str = ""
    has_llm: bool = True
    error: str | None = None


@app.get("/api/health")
def health():
    d = {
        "ok": True,
        "neo4j": settings.neo4j_uri,
        "llm_configured": bool(settings.api_key and settings.base_url),
    }
    d.update(lexical_index_status())
    return d


@app.get("/")
def index():
    p = settings.static_dir / "index.html"
    if not p.is_file():
        return {"message": "缺少 static/index.html，可访问 /docs 调试 API。"}
    return FileResponse(str(p))


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    q = req.query.strip()
    if not q:
        raise HTTPException(status_code=400, detail="query 为空")
    try:
        get_llm()
    except ValueError as e:
        return ChatResponse(answer="", error=str(e), has_llm=False)
    try:
        answer, ctx = run_rag(q, req.history)
        return ChatResponse(
            answer=answer,
            disease_names=ctx.disease_names,
            stated_symptoms=ctx.stated_symptoms,
            kg_text=(ctx.kg_text[:8000] if ctx.kg_text else ""),
            fusion_info=ctx.fusion_info,
            memory_info=ctx.memory_info,
            cypher_debug=ctx.cypher_debug,
        )
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"RAG: {e!s}") from e


def _ndjson_error(message: str):
    b = (json.dumps({"type": "error", "message": message}, ensure_ascii=False) + "\n").encode(
        "utf-8"
    )

    def _one():
        yield b

    return StreamingResponse(_one(), media_type="application/x-ndjson")


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest):
    """
    流式回答：application/x-ndjson，每行一个 JSON 对象。
    首行 type=meta（检索信息），随后多行 type=delta 含 text 片段，末行 type=done。
    错误时单行 type=error。
    """
    q = req.query.strip()
    if not q:
        raise HTTPException(status_code=400, detail="query 为空")
    try:
        get_llm()
    except ValueError as e:
        return _ndjson_error(str(e))

    def gen():
        try:
            # 在检索前立即推一行，让客户端尽快收到首包（避免在 prepare_rag 完成前无字节可读）
            yield (
                json.dumps(
                    {
                        "type": "status",
                        "message": "正在连接检索与知识库…",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            ).encode("utf-8")
            messages, ctx = prepare_rag(q, req.history)
            meta = context_to_stream_meta(ctx)
            yield (
                json.dumps({"type": "meta", **meta}, ensure_ascii=False) + "\n"
            ).encode("utf-8")
            for piece in iter_text_stream(messages):
                yield (
                    json.dumps(
                        {"type": "delta", "text": piece},
                        ensure_ascii=False,
                    )
                    + "\n"
                ).encode("utf-8")
            yield (json.dumps({"type": "done"}, ensure_ascii=False) + "\n").encode("utf-8")
        except Exception as e:  # noqa: BLE001
            yield (
                json.dumps(
                    {"type": "error", "message": f"RAG: {e!s}"},
                    ensure_ascii=False,
                )
                + "\n"
            ).encode("utf-8")

    return StreamingResponse(
        gen(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
