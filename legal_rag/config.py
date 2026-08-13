"""法律 RAG 的显式配置，始终从项目根目录加载 .env。"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr

from .exceptions import LegalRagConfigurationError


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class LegalRagSettings(BaseModel):
    """法律问答需要的模型、索引和安全阈值配置。"""

    api_key: SecretStr
    chat_base_url: str
    chat_model: str
    embedding_model: str
    embedding_dimensions: int = Field(gt=0)
    rerank_model: str = "qwen3-rerank"
    faiss_index_path: Path
    faiss_metadata_path: Path
    candidate_count: int = Field(default=12, ge=1, le=500)
    top_k: int = Field(default=5, ge=1, le=20)
    max_retrieval_attempts: int = Field(default=2, ge=1, le=3)
    min_rerank_score: float = Field(default=0.25, ge=0.0, le=1.0)
    timeout_seconds: float = Field(default=60.0, gt=0)
    query_rewrite_enabled: bool = False
    query_rewrite_model: str = "qwen-plus"

    @property
    def rerank_base_url(self) -> str:
        """将聊天/嵌入兼容地址转换为 qwen3-rerank 的兼容地址。"""
        suffix = "/compatible-mode/v1"
        if not self.chat_base_url.rstrip("/").endswith(suffix):
            raise LegalRagConfigurationError("BAILIAN_BASE_URL 必须是 HTTPS compatible-mode/v1 地址")
        return self.chat_base_url.rstrip("/")[: -len(suffix)] + "/compatible-api/v1"


def _path_from_env(name: str, default: str) -> Path:
    value = os.getenv(name, default).strip()
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_legal_rag_settings() -> LegalRagSettings:
    """读取项目根目录 .env，且不覆盖优先级更高的系统环境变量。"""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    api_key = os.getenv("DASHSCOPE_API_KEY")
    base_url = os.getenv("BAILIAN_BASE_URL")
    if not api_key:
        raise LegalRagConfigurationError("缺少 DASHSCOPE_API_KEY")
    if not base_url:
        raise LegalRagConfigurationError("缺少 BAILIAN_BASE_URL")

    settings = LegalRagSettings(
        api_key=SecretStr(api_key),
        chat_base_url=base_url,
        chat_model=os.getenv("RAG_CHAT_MODEL", os.getenv("BAILIAN_MODEL", "qwen-plus")).strip(),
        embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-v4").strip(),
        embedding_dimensions=int(os.getenv("EMBEDDING_DIMENSIONS", "1024")),
        rerank_model=os.getenv("RAG_RERANK_MODEL", "qwen3-rerank").strip(),
        faiss_index_path=_path_from_env("FAISS_INDEX_PATH", "legal_knowledge_base/faiss/index.faiss"),
        faiss_metadata_path=_path_from_env("FAISS_METADATA_PATH", "legal_knowledge_base/faiss/metadata.jsonl"),
        candidate_count=int(os.getenv("RAG_CANDIDATE_COUNT", "12")),
        top_k=int(os.getenv("RAG_TOP_K", "5")),
        max_retrieval_attempts=int(os.getenv("RAG_MAX_RETRIEVAL_ATTEMPTS", "2")),
        min_rerank_score=float(os.getenv("RAG_MIN_RERANK_SCORE", "0.25")),
        timeout_seconds=float(os.getenv("RAG_TIMEOUT_SECONDS", "60")),
        query_rewrite_enabled=os.getenv("RAG_ENABLE_QUERY_REWRITE", "false").strip().lower() in {"1", "true", "yes", "on"},
        query_rewrite_model=os.getenv("RAG_QUERY_REWRITE_MODEL", os.getenv("RAG_CHAT_MODEL", os.getenv("BAILIAN_MODEL", "qwen-plus"))).strip(),
    )
    if not settings.chat_model or not settings.embedding_model or not settings.rerank_model:
        raise LegalRagConfigurationError("RAG 模型配置不能为空")
    return settings
