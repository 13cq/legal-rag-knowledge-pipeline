"""将经过验证的法律知识块提供给模型，并对生成答案进行二次依据校验。"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from .config import LegalRagSettings
from .exceptions import AnswerVerificationError, RetrievalUnavailableError
from .prompts import ANSWER_VERIFIER_SYSTEM_PROMPT, CITATION_REPAIR_SYSTEM_PROMPT, LEGAL_RAG_SYSTEM_PROMPT
from .retrieval import BailianReranker, FaissRetriever, VerifiedRetriever
from .schemas import LegalChunk, LegalRagResult
from .query_rewriter import QueryRewriter


NO_EVIDENCE_ANSWER = "当前知识库未检索到足够依据，无法据此作答。"
_CITATION_PATTERN = re.compile(r"\[([A-Za-z0-9_-]+)\]")


class LegalKnowledgeRagAgent:
    """不允许无验证证据进入上下文或未经校验的回答离开 Agent。"""

    def __init__(
        self,
        settings: LegalRagSettings,
        *,
        chat_client: Any | None = None,
        retriever: FaissRetriever | None = None,
        reranker: BailianReranker | None = None,
        query_rewriter: QueryRewriter | None = None,
    ) -> None:
        self.settings = settings
        if chat_client is None:
            try:
                from openai import OpenAI
            except ImportError as error:
                raise RetrievalUnavailableError("缺少 openai 依赖") from error
            chat_client = OpenAI(
                api_key=settings.api_key.get_secret_value(),
                base_url=settings.chat_base_url,
                timeout=settings.timeout_seconds,
            )
        self.chat_client = chat_client
        self.verified_retriever = VerifiedRetriever(
            settings,
            retriever or FaissRetriever(settings),
            reranker or BailianReranker(settings),
        )
        self.query_rewriter = query_rewriter or (QueryRewriter(settings, self.chat_client) if settings.query_rewrite_enabled else None)

    @staticmethod
    def _evidence_text(evidence: list[LegalChunk]) -> str:
        return "\n\n".join(
            f"[证据 {item.chunk_id}]\n章节：{' > '.join(item.heading_path)}\n正文：{item.text}"
            for item in evidence
        )

    @staticmethod
    def _content(response: Any) -> str:
        content = response.choices[0].message.content
        if not isinstance(content, str) or not content.strip():
            raise AnswerVerificationError("模型未返回可验证的答案")
        return content.strip()

    def _verify_answer(self, question: str, answer: str, evidence: list[LegalChunk]) -> tuple[bool, str, list[str]]:
        allowed_ids = {item.chunk_id for item in evidence}
        citations = _CITATION_PATTERN.findall(answer)
        if not citations:
            return False, "生成答案缺少知识块引用", []
        if any(chunk_id not in allowed_ids for chunk_id in citations):
            return False, "生成答案引用了未检索到的知识块", []
        messages = [
            {"role": "system", "content": ANSWER_VERIFIER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"问题：{question}\n\n证据：\n{self._evidence_text(evidence)}\n\n待验证答案：\n{answer}",
            },
        ]
        try:
            response = self.chat_client.chat.completions.create(
                model=self.settings.chat_model,
                messages=messages,
                temperature=0,
            )
            decision = json.loads(self._content(response))
            if decision.get("grounded") is True:
                return True, "答案已通过依据校验", list(dict.fromkeys(citations))
            return False, str(decision.get("reason", "答案验证器判定依据不足")), []
        except (json.JSONDecodeError, KeyError, IndexError, TypeError, AnswerVerificationError):
            return False, "答案验证器未返回有效 JSON 结论", []
        except Exception:
            return False, "答案验证器不可用，已按安全策略拒答", []

    @staticmethod
    def _has_valid_citations(answer: str, evidence: list[LegalChunk]) -> bool:
        citations = _CITATION_PATTERN.findall(answer)
        allowed_ids = {item.chunk_id for item in evidence}
        return bool(citations) and all(chunk_id in allowed_ids for chunk_id in citations)

    def _repair_citations(self, question: str, answer: str, evidence: list[LegalChunk]) -> str | None:
        """最多一次受控修复；修复后仍须经过原有后置 Verifier。"""
        try:
            response = self.chat_client.chat.completions.create(
                model=self.settings.chat_model,
                messages=[
                    {"role": "system", "content": CITATION_REPAIR_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"问题：{question}\n\n证据：\n{self._evidence_text(evidence)}\n\n待修订答案：\n{answer}",
                    },
                ],
                temperature=0,
            )
            repaired = self._content(response)
            return repaired if self._has_valid_citations(repaired, evidence) else None
        except Exception:
            return None

    def run(self, question: str, *, history_text: str = "") -> LegalRagResult:
        """回答问题；任一证据关卡失败均 fail closed，不生成无依据结论。"""
        question = question.strip()
        if not question:
            return LegalRagResult(answer=NO_EVIDENCE_ANSWER, grounded=False, withheld=True, rejection_reason="问题为空")
        retrieval_query = question
        if self.query_rewriter is not None:
            try:
                retrieval_query = self.query_rewriter.rewrite(question, history_text)
            except Exception:
                retrieval_query = question
        evidence, attempts = self.verified_retriever.retrieve(retrieval_query)
        if not evidence:
            return LegalRagResult(
                answer=NO_EVIDENCE_ANSWER,
                grounded=False,
                withheld=True,
                rejection_reason=attempts[-1].reason if attempts else "未检索到可用证据",
                retrieval_attempts=attempts,
                retrieval_query=retrieval_query,
            )
        try:
            response = self.chat_client.chat.completions.create(
                model=self.settings.chat_model,
                messages=[
                    {"role": "system", "content": LEGAL_RAG_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"问题：{question}\n\n【证据】\n{self._evidence_text(evidence)}",
                    },
                ],
                temperature=0,
            )
            answer = self._content(response)
        except Exception:
            return LegalRagResult(
                answer=NO_EVIDENCE_ANSWER,
                grounded=False,
                withheld=True,
                rejection_reason="回答生成服务不可用，已按安全策略拒答",
                retrieval_attempts=attempts,
                evidence=evidence,
                retrieval_query=retrieval_query,
            )
        citation_repair_attempts = 0
        if not self._has_valid_citations(answer, evidence):
            citation_repair_attempts = 1
            repaired = self._repair_citations(question, answer, evidence)
            if repaired is not None:
                answer = repaired
        grounded, reason, citations = self._verify_answer(question, answer, evidence)
        if not grounded:
            return LegalRagResult(
                answer=NO_EVIDENCE_ANSWER,
                grounded=False,
                withheld=True,
                rejection_reason=reason,
                citation_repair_attempts=citation_repair_attempts,
                retrieval_attempts=attempts,
                evidence=evidence,
                retrieval_query=retrieval_query,
            )
        return LegalRagResult(
            answer=answer,
            citations=citations,
            grounded=True,
            withheld=False,
            citation_repair_attempts=citation_repair_attempts,
            retrieval_attempts=attempts,
            evidence=evidence,
            retrieval_query=retrieval_query,
        )
