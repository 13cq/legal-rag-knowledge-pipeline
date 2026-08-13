"""法律 RAG 的稳定数据结构。"""

from __future__ import annotations

from pydantic import BaseModel, Field


class LegalChunk(BaseModel):
    """经召回或重排序得到的一条可追溯知识块。"""

    chunk_id: str
    text: str
    heading_path: list[str] = Field(default_factory=list)
    vector_score: float | None = None
    rerank_score: float | None = None


class RetrievalAttempt(BaseModel):
    """一次有界检索尝试的审计记录。"""

    attempt: int
    query: str
    candidate_count: int
    accepted: bool
    reason: str


class LegalRagResult(BaseModel):
    """用户可获得的答案及其检索、验证状态。"""

    answer: str
    citations: list[str] = Field(default_factory=list)
    grounded: bool
    withheld: bool
    rejection_reason: str | None = None
    citation_repair_attempts: int = 0
    retrieval_attempts: list[RetrievalAttempt] = Field(default_factory=list)
    evidence: list[LegalChunk] = Field(default_factory=list)
    retrieval_query: str | None = None
