"""法律 RAG 的离线回归测试：不读取真实 .env，不请求任何模型服务。"""

from __future__ import annotations

import json
from types import SimpleNamespace

import faiss
import numpy as np

from legal_rag.agent import LegalKnowledgeRagAgent, NO_EVIDENCE_ANSWER
from legal_rag.config import LegalRagSettings
import legal_rag.config as rag_config
from legal_rag.retrieval import BailianReranker, FaissRetriever, VerifiedRetriever
from legal_rag.query_rewriter import QueryRewriter
from legal_rag.schemas import LegalChunk
from pydantic import SecretStr


def _settings(tmp_path, *, attempts: int = 2) -> LegalRagSettings:
    index = faiss.IndexFlatIP(2)
    vectors = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    faiss.normalize_L2(vectors)
    index.add(vectors)
    index_path = tmp_path / "index.faiss"
    metadata_path = tmp_path / "metadata.jsonl"
    faiss.write_index(index, str(index_path))
    metadata_path.write_text(
        "\n".join(
            json.dumps(item, ensure_ascii=False)
            for item in [
                {"chunk_id": "chunk-a", "text": "著作权案件的管辖规定。", "heading_path": ["程序审查", "管辖"]},
                {"chunk_id": "chunk-b", "text": "侵权行为地法院可以受理。", "heading_path": ["程序审查", "管辖"]},
            ]
        ),
        encoding="utf-8",
    )
    return LegalRagSettings(
        api_key=SecretStr("test-key"),
        chat_base_url="https://workspace.example.com/compatible-mode/v1",
        chat_model="test-chat",
        embedding_model="test-embedding",
        embedding_dimensions=2,
        faiss_index_path=index_path,
        faiss_metadata_path=metadata_path,
        candidate_count=1,
        top_k=1,
        max_retrieval_attempts=attempts,
        min_rerank_score=0.5,
    )


class _RerankClient:
    def __init__(self, scores: list[float]) -> None:
        self.scores = scores
        self.calls: list[dict[str, object]] = []

    def post(self, _path, *, body, cast_to):  # noqa: ANN001
        self.calls.append(body)
        return {"results": [{"index": 0, "relevance_score": self.scores[len(self.calls) - 1]}]}


class _ChatClient:
    def __init__(self, answers: list[str]) -> None:
        self.answers = answers
        self.calls: list[dict[str, object]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):  # noqa: ANN003
        self.calls.append(kwargs)
        content = self.answers[len(self.calls) - 1]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def _retriever(settings: LegalRagSettings) -> FaissRetriever:
    return FaissRetriever(settings, embedding_fn=lambda _query: np.asarray([1.0, 0.0], dtype=np.float32))


def test_rag_settings_load_explicit_project_env_without_reading_real_env(monkeypatch) -> None:
    loaded: dict[str, object] = {}
    monkeypatch.setattr(rag_config, "load_dotenv", lambda path, override: loaded.update(path=path, override=override))
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    monkeypatch.setenv("BAILIAN_BASE_URL", "https://workspace.example.com/compatible-mode/v1")
    monkeypatch.setenv("BAILIAN_MODEL", "test-chat")

    settings = rag_config.load_legal_rag_settings()

    assert loaded == {"path": rag_config.PROJECT_ROOT / ".env", "override": False}
    assert settings.api_key.get_secret_value() == "test-key"
    assert settings.max_retrieval_attempts == 2


def test_reranker_reorders_candidates_and_uses_compatible_api(tmp_path) -> None:
    settings = _settings(tmp_path)
    client = _RerankClient([0.91])
    chunks = [
        LegalChunk(chunk_id="chunk-a", text="A"),
        LegalChunk(chunk_id="chunk-b", text="B"),
    ]
    reranker = BailianReranker(settings, client=client)

    result = reranker.rerank("问题", chunks, top_k=1)

    assert result[0].chunk_id == "chunk-a"
    assert result[0].rerank_score == 0.91
    assert settings.rerank_base_url == "https://workspace.example.com/compatible-api/v1"
    assert client.calls[0]["model"] == "qwen3-rerank"
    assert client.calls[0]["top_n"] == 1


def test_pre_verifier_retries_only_up_to_configured_limit(tmp_path) -> None:
    settings = _settings(tmp_path, attempts=2)
    rerank_client = _RerankClient([0.12, 0.86])
    pipeline = VerifiedRetriever(settings, _retriever(settings), BailianReranker(settings, client=rerank_client))

    evidence, attempts = pipeline.retrieve("著作权案件中哪个法院有管辖权？")

    assert len(attempts) == 2
    assert attempts[0].accepted is False
    assert attempts[1].accepted is True
    assert len(rerank_client.calls) == settings.max_retrieval_attempts
    assert evidence[0].rerank_score == 0.86


def test_scope_verifier_rejects_out_of_scope_question_before_embedding(tmp_path) -> None:
    settings = _settings(tmp_path)
    rerank_client = _RerankClient([0.93])
    pipeline = VerifiedRetriever(settings, _retriever(settings), BailianReranker(settings, client=rerank_client))

    evidence, attempts = pipeline.retrieve("企业所得税汇算清缴需要提交哪些材料？")

    assert evidence == []
    assert attempts[0].attempt == 0
    assert "检索前安全拒答" in attempts[0].reason
    assert rerank_client.calls == []


def test_agent_returns_answer_only_after_post_answer_verifier_passes(tmp_path) -> None:
    settings = _settings(tmp_path)
    chat = _ChatClient(["可以向侵权行为地法院起诉。[chunk-a]", '{"grounded": true, "reason": "有直接依据"}'])
    agent = LegalKnowledgeRagAgent(
        settings,
        chat_client=chat,
        retriever=_retriever(settings),
        reranker=BailianReranker(settings, client=_RerankClient([0.93])),
    )

    result = agent.run("著作权侵权案件可以在哪个法院起诉？")

    assert result.grounded is True
    assert result.withheld is False
    assert result.citations == ["chunk-a"]
    assert len(chat.calls) == 2
    assert "【证据】" in chat.calls[0]["messages"][1]["content"]
    assert "response_format" not in chat.calls[1]


def test_agent_withholds_answer_with_unknown_citation(tmp_path) -> None:
    settings = _settings(tmp_path)
    chat = _ChatClient(["可以向任何法院起诉。[not-in-evidence]"])
    agent = LegalKnowledgeRagAgent(
        settings,
        chat_client=chat,
        retriever=_retriever(settings),
        reranker=BailianReranker(settings, client=_RerankClient([0.93])),
    )

    result = agent.run("著作权侵权案件可以在哪个法院起诉？")

    assert result.answer == NO_EVIDENCE_ANSWER
    assert result.grounded is False
    assert result.withheld is True
    assert result.rejection_reason == "生成答案引用了未检索到的知识块"
    assert result.citation_repair_attempts == 1
    assert len(chat.calls) == 2


def test_agent_repairs_missing_citation_once_before_verifying(tmp_path) -> None:
    settings = _settings(tmp_path)
    chat = _ChatClient([
        "可以向侵权行为地法院起诉。",
        "可以向侵权行为地法院起诉。[chunk-a]",
        '{"grounded": true, "reason": "有直接依据"}',
    ])
    agent = LegalKnowledgeRagAgent(
        settings,
        chat_client=chat,
        retriever=_retriever(settings),
        reranker=BailianReranker(settings, client=_RerankClient([0.93])),
    )

    result = agent.run("著作权侵权案件可以在哪个法院起诉？")

    assert result.grounded is True
    assert result.citation_repair_attempts == 1
    assert result.citations == ["chunk-a"]
    assert len(chat.calls) == 3


def test_query_rewriter_skips_model_call_without_history(tmp_path) -> None:
    settings = _settings(tmp_path)
    chat = _ChatClient([])
    rewriter = QueryRewriter(settings, chat)

    query = rewriter.rewrite("那该去哪里起诉？")

    assert query == "那该去哪里起诉？"
    assert chat.calls == []
