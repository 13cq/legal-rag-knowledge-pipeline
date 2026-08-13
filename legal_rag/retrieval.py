"""Faiss 召回、百炼 Reranker 和进入提示词前的证据验证。"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any

import faiss
import numpy as np

from .config import LegalRagSettings
from .exceptions import RetrievalUnavailableError
from .schemas import LegalChunk, RetrievalAttempt


# 当前知识库仅覆盖著作权审判实务。宁可让缺少领域上下文的问题拒答，也不让通用法律词误触发生成。
COPYRIGHT_SCOPE_TERMS = frozenset(
    {
        "著作权", "版权", "作品", "计算机软件", "软件著作权", "视听作品", "影视作品",
        "发表权", "署名权", "修改权", "复制权", "发行权", "展览权", "表演权", "放映权",
        "广播权", "改编权", "翻译权", "汇编权", "邻接权", "表演者", "录音录像",
        "广播组织", "信息网络传播", "技术措施", "著作权合同", "知识产权",
    }
)


class KnowledgeScopeVerifier:
    """在调用嵌入服务前拦截明显不属于当前著作权知识库的问题。"""

    def verify(self, question: str) -> tuple[bool, str]:
        if any(term in question for term in COPYRIGHT_SCOPE_TERMS):
            return True, "问题包含著作权知识库领域关键词"
        return False, "问题未体现著作权知识库范围，已在检索前安全拒答"


class FaissRetriever:
    """从本地余弦 Faiss 索引取得候选知识块。"""

    def __init__(
        self,
        settings: LegalRagSettings,
        *,
        embedding_client: Any | None = None,
        embedding_fn: Callable[[str], np.ndarray] | None = None,
    ) -> None:
        self.settings = settings
        self.embedding_fn = embedding_fn
        self.index = faiss.read_index(str(settings.faiss_index_path))
        self.metadata = [
            json.loads(line)
            for line in settings.faiss_metadata_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if self.index.ntotal != len(self.metadata):
            raise RetrievalUnavailableError("Faiss 索引与元数据数量不一致")
        if embedding_client is None and embedding_fn is None:
            try:
                from openai import OpenAI
            except ImportError as error:
                raise RetrievalUnavailableError("缺少 openai 依赖") from error
            embedding_client = OpenAI(
                api_key=settings.api_key.get_secret_value(),
                base_url=settings.chat_base_url,
                timeout=settings.timeout_seconds,
            )
        self.embedding_client = embedding_client

    def _embed(self, query: str) -> np.ndarray:
        if self.embedding_fn is not None:
            vector = np.asarray(self.embedding_fn(query), dtype=np.float32)
        else:
            try:
                response = self.embedding_client.embeddings.create(
                    model=self.settings.embedding_model,
                    input=query,
                    dimensions=self.settings.embedding_dimensions,
                    encoding_format="float",
                )
                vector = np.asarray(response.data[0].embedding, dtype=np.float32)
            except Exception as error:
                raise RetrievalUnavailableError("向量查询失败，请检查嵌入模型和网络") from error
        if vector.ndim == 1:
            vector = vector.reshape(1, -1)
        if vector.shape != (1, self.settings.embedding_dimensions):
            raise RetrievalUnavailableError("查询向量维度与 Faiss 索引配置不一致")
        faiss.normalize_L2(vector)
        return vector

    def search(self, query: str, *, limit: int) -> list[LegalChunk]:
        scores, ids = self.index.search(self._embed(query), min(limit, self.index.ntotal))
        hits: list[LegalChunk] = []
        for score, faiss_id in zip(scores[0], ids[0]):
            if faiss_id < 0:
                continue
            item = self.metadata[int(faiss_id)]
            hits.append(
                LegalChunk(
                    chunk_id=str(item["chunk_id"]),
                    text=str(item["text"]),
                    heading_path=list(item.get("heading_path", [])),
                    vector_score=float(score),
                )
            )
        return hits


class BailianReranker:
    """调用 qwen3-rerank，对向量候选作二次语义排序。"""

    def __init__(self, settings: LegalRagSettings, *, client: Any | None = None) -> None:
        self.settings = settings
        if client is None:
            try:
                from openai import OpenAI
            except ImportError as error:
                raise RetrievalUnavailableError("缺少 openai 依赖") from error
            client = OpenAI(
                api_key=settings.api_key.get_secret_value(),
                base_url=settings.rerank_base_url,
                timeout=settings.timeout_seconds,
            )
        self.client = client

    @staticmethod
    def _as_mapping(value: Any) -> Mapping[str, Any]:
        if isinstance(value, Mapping):
            return value
        if hasattr(value, "model_dump"):
            return value.model_dump()
        raise RetrievalUnavailableError("Reranker 返回格式无效")

    def rerank(self, query: str, chunks: list[LegalChunk], *, top_k: int) -> list[LegalChunk]:
        if not chunks:
            return []
        try:
            response = self.client.post(
                "/reranks",
                body={
                    "model": self.settings.rerank_model,
                    "query": query,
                    "documents": [chunk.text for chunk in chunks],
                    "top_n": min(top_k, len(chunks)),
                    "instruct": "Given a legal question, retrieve passages that directly support an answer.",
                },
                cast_to=object,
            )
            payload = self._as_mapping(response)
            results = payload.get("results")
            if not isinstance(results, list):
                raise RetrievalUnavailableError("Reranker 返回中缺少 results")
            ordered: list[LegalChunk] = []
            for result in results:
                row = self._as_mapping(result)
                index, score = row.get("index"), row.get("relevance_score")
                if not isinstance(index, int) or not 0 <= index < len(chunks) or not isinstance(score, (int, float)):
                    raise RetrievalUnavailableError("Reranker 返回条目无效")
                ordered.append(chunks[index].model_copy(update={"rerank_score": float(score)}))
            return ordered
        except RetrievalUnavailableError:
            raise
        except Exception as error:
            raise RetrievalUnavailableError("重排序请求失败，请检查 qwen3-rerank 配置和网络") from error


class RetrievalVerifier:
    """在知识块进入生成提示词前执行 fail-closed 的相关性检查。"""

    def __init__(self, min_rerank_score: float) -> None:
        self.min_rerank_score = min_rerank_score

    def verify(self, chunks: list[LegalChunk]) -> tuple[bool, str, list[LegalChunk]]:
        unique: list[LegalChunk] = []
        seen_ids: set[str] = set()
        seen_texts: set[str] = set()
        for chunk in chunks:
            if chunk.chunk_id in seen_ids or chunk.text in seen_texts:
                continue
            seen_ids.add(chunk.chunk_id)
            seen_texts.add(chunk.text)
            unique.append(chunk)
        if not unique:
            return False, "未召回可用知识块", []
        best_score = max(chunk.rerank_score or 0.0 for chunk in unique)
        if best_score < self.min_rerank_score:
            return False, f"最高重排分数未达到阈值 {self.min_rerank_score:.2f}", []
        return True, "存在通过重排阈值的去重证据", unique


class VerifiedRetriever:
    """有限重试的“召回 → 重排 → 验证”流水线。"""

    def __init__(self, settings: LegalRagSettings, retriever: FaissRetriever, reranker: BailianReranker) -> None:
        self.settings = settings
        self.retriever = retriever
        self.reranker = reranker
        self.scope_verifier = KnowledgeScopeVerifier()
        self.verifier = RetrievalVerifier(settings.min_rerank_score)

    @staticmethod
    def _query_for_attempt(question: str, attempt: int) -> str:
        if attempt == 1:
            return question
        return f"请在著作权法原理解读与审判实务中查找能直接回答的问题：{question}"

    def retrieve(self, question: str) -> tuple[list[LegalChunk], list[RetrievalAttempt]]:
        attempts: list[RetrievalAttempt] = []
        in_scope, scope_reason = self.scope_verifier.verify(question)
        if not in_scope:
            return [], [
                RetrievalAttempt(
                    attempt=0,
                    query=question,
                    candidate_count=0,
                    accepted=False,
                    reason=scope_reason,
                )
            ]
        for attempt in range(1, self.settings.max_retrieval_attempts + 1):
            query = self._query_for_attempt(question, attempt)
            limit = min(self.settings.candidate_count * attempt, self.retriever.index.ntotal)
            candidates = self.retriever.search(query, limit=limit)
            ranked = self.reranker.rerank(query, candidates, top_k=self.settings.top_k)
            accepted, reason, evidence = self.verifier.verify(ranked)
            attempts.append(
                RetrievalAttempt(
                    attempt=attempt,
                    query=query,
                    candidate_count=len(candidates),
                    accepted=accepted,
                    reason=reason,
                )
            )
            if accepted:
                return evidence, attempts
        return [], attempts
