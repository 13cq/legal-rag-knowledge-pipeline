"""可选的法律检索 Query 改写。"""

from __future__ import annotations

import re
from typing import Any

from .config import LegalRagSettings


QUERY_REWRITE_SYSTEM_PROMPT = """你是法律知识库检索查询改写器。结合对话历史，将当前问题改写为一条简洁、可用于法律知识库召回的检索 Query。
不回答法律问题；不虚构事实；只输出改写后的 Query，不要解释。"""


def _normalise(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


class QueryRewriter:
    """仅在提供历史时改写，单用户本地模式不维护缓存状态。"""

    def __init__(self, settings: LegalRagSettings, client: Any) -> None:
        self.settings = settings
        self.client = client

    def rewrite(self, question: str, history_text: str = "") -> str:
        if not history_text.strip():
            return question
        response = self.client.chat.completions.create(
            model=self.settings.query_rewrite_model,
            messages=[
                {"role": "system", "content": QUERY_REWRITE_SYSTEM_PROMPT},
                {"role": "user", "content": f"对话历史：\n{history_text}\n\n当前问题：\n{question}"},
            ],
            temperature=0,
            max_tokens=128,
        )
        rewritten = response.choices[0].message.content
        if not isinstance(rewritten, str) or not (rewritten := _normalise(rewritten)):
            return question
        return rewritten
