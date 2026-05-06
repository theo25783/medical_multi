"""单例连接 Neo4j，与建库 `gz_build_kg.py` 均使用 py2neo。"""

from functools import lru_cache

from py2neo import Graph

from app.config import settings


@lru_cache
def get_graph() -> Graph:
    """首次调用时建连；失败时由上层捕获并回退为仅语料检索。"""
    return Graph(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password),
    )
