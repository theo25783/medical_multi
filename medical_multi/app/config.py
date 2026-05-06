"""
应用配置：从 .env 读取 LLM、Neo4j、数据路径（与建库脚本 gz_build_kg.py 的默认一致）。
"""
import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# 在解析 Settings 之前加载 .env
load_dotenv(override=True)

_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Pydantic 会合并环境变量；与 dotenv 中的 Api_Key / Base_Url 兼容。"""

    model_config = SettingsConfigDict(
        env_file=(".env",),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Neo4j（bolt 地址与认证需与建库时相同）---
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "123456789"

    # --- 大模型（OpenAI 兼容接口）---
    api_key: str = ""
    base_url: str = ""
    llm_model: str = "tongyi-xiaomi-analysis-flash"

    # --- 本地数据与前端静态资源 ---
    medical_json_path: Path = _ROOT / "data" / "medical.json"
    static_dir: Path = _ROOT / "static"

    # --- 向量 + BM25（FAISS 目录与 Ollama 嵌入，与 retriever_HyRe / index 一致）---
    faiss_dir: Path = _ROOT / "faiss_knowledge_db"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_embed_model: str = "bge-m3:latest"
    # 三路 RRF：每路取 top-k，再融合为 rrf_top_n 条
    rrf_k_per_channel: int = 5
    rrf_fusion_k: int = 10
    rrf_top_n: int = 5
    fused_doc_max_chars: int = 12000

    # 对话记忆：仅保留最近 memory_max_rounds 个「问答对」的原文，更早内容经 LLM 压缩进 Prompt
    memory_max_rounds: int = 5
    memory_compress_max_in_chars: int = 20000  # 送入「压缩」的旧对话最大字符，超出截断

    # 进程启动时预加载 FAISS/Ollama 嵌入/Neo4j 等，减轻首问冷启动（可用 WARMUP_ON_STARTUP=0 关闭）
    warmup_on_startup: bool = True

    @model_validator(mode="after")
    def _merge_llm_env(self):
        if not self.api_key:
            self.api_key = os.getenv("Api_Key", "") or os.getenv("API_KEY", "")
        if not self.base_url:
            self.base_url = os.getenv("Base_Url", "") or os.getenv("BASE_URL", "")
        return self


settings = Settings()
