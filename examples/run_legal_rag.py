"""运行受证据约束的法律知识库问答 Agent。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


# 支持在项目根目录直接运行：python examples/run_legal_rag.py "问题"。
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from legal_rag import LegalKnowledgeRagAgent, load_legal_rag_settings
from legal_rag.exceptions import LegalRagError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="法律知识库 RAG 问答")
    parser.add_argument("question", help="待回答的法律问题")
    parser.add_argument("--show-evidence", action="store_true", help="显示本次实际使用的证据块")
    args = parser.parse_args(argv)
    try:
        result = LegalKnowledgeRagAgent(load_legal_rag_settings()).run(args.question)
    except LegalRagError as error:
        print(f"运行失败：{error}")
        return 2
    print(result.answer)
    print(f"\n依据校验：{'通过' if result.grounded else '未通过（已拒答）'}；检索次数：{len(result.retrieval_attempts)}")
    if result.withheld and result.rejection_reason:
        print(f"拒答原因：{result.rejection_reason}")
    if args.show_evidence:
        for item in result.evidence:
            print(f"\n[{item.chunk_id}] {' > '.join(item.heading_path)}")
    return 0 if result.grounded else 1


if __name__ == "__main__":
    raise SystemExit(main())
