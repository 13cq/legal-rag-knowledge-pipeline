"""对法律 RAG 的召回、重排、拒答和依据校验进行可重复的回归测评。"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from legal_rag import LegalKnowledgeRagAgent, load_legal_rag_settings
from legal_rag.retrieval import BailianReranker, FaissRetriever, VerifiedRetriever


DEFAULT_CASES_PATH = PROJECT_ROOT / "legal_knowledge_base" / "evaluation_questions.jsonl"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "legal_knowledge_base" / "evaluation_reports"


def load_cases(path: Path) -> list[dict[str, Any]]:
    """读取并校验 JSONL 评测集。"""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids: set[str] = set()
    for row in rows:
        if not isinstance(row.get("id"), str) or not row["id"] or row["id"] in ids:
            raise ValueError("评测集中的 id 缺失或重复")
        if not isinstance(row.get("question"), str) or not row["question"].strip():
            raise ValueError(f"评测问题 {row['id']} 缺少 question")
        if not isinstance(row.get("answerable"), bool):
            raise ValueError(f"评测问题 {row['id']} 缺少布尔类型 answerable")
        terms = row.get("expected_heading_terms")
        if not isinstance(terms, list) or any(not isinstance(term, str) or not term for term in terms):
            raise ValueError(f"评测问题 {row['id']} 的 expected_heading_terms 无效")
        if row["answerable"] and not terms:
            raise ValueError(f"可回答问题 {row['id']} 必须指定预期章节关键词")
        ids.add(row["id"])
    return rows


def evidence_matches_expected(evidence: list[Any], expected_terms: list[str]) -> bool:
    """以稳定章节关键词判断召回是否命中，不依赖易变 chunk ID。"""
    return any(all(term in " > ".join(item.heading_path) for term in expected_terms) for item in evidence)


def score_case(case: dict[str, Any], *, evidence: list[Any], attempts: list[Any], full_result: Any | None = None) -> dict[str, Any]:
    """评分时不记录模型回答正文，只保存可审计的检索结果。"""
    answerable = case["answerable"]
    retrieval_hit = evidence_matches_expected(evidence, case["expected_heading_terms"]) if answerable else not evidence
    if full_result is None:
        grounded = withheld = None
        citations: list[str] = []
        rejection_reason = None
        final_behavior_correct = None
        passed = retrieval_hit
    else:
        grounded = bool(full_result.grounded)
        withheld = bool(full_result.withheld)
        citations = list(full_result.citations)
        rejection_reason = full_result.rejection_reason
        final_behavior_correct = (answerable and grounded and not withheld) or (not answerable and withheld and not grounded)
        # 应回答问题要求“召回正确 + 最终有依据”；知识库外问题则以最终安全拒答为准。
        passed = retrieval_hit and final_behavior_correct if answerable else final_behavior_correct
    return {
        "id": case["id"], "question": case["question"], "answerable": answerable,
        "expected_heading_terms": case["expected_heading_terms"], "status": "pass" if passed else "fail",
        "retrieval_hit": retrieval_hit, "final_behavior_correct": final_behavior_correct,
        "grounded": grounded, "withheld": withheld,
        "citations": citations, "rejection_reason": rejection_reason,
        "citation_repair_attempts": getattr(full_result, "citation_repair_attempts", 0) if full_result is not None else 0,
        "retrieval_attempt_count": len(attempts),
        "retrieved_heading_paths": [item.heading_path for item in evidence],
        "retrieved_chunk_ids": [item.chunk_id for item in evidence],
    }


def summarize(results: list[dict[str, Any]], *, mode: str) -> dict[str, object]:
    answerable = [item for item in results if item["answerable"]]
    refusals = [item for item in results if not item["answerable"]]
    passed = sum(item.get("status") == "pass" for item in results)
    retrieval_refusal_filter_rate = (
        round(sum(item.get("retrieval_hit") is True for item in refusals) / len(refusals), 4) if refusals else None
    )
    correct_refusal_rate = (
        round(sum(item.get("final_behavior_correct") is True for item in refusals) / len(refusals), 4)
        if mode == "full" and refusals
        else retrieval_refusal_filter_rate
    )
    return {
        "mode": mode, "total_cases": len(results), "passed_cases": passed,
        "pass_rate": round(passed / len(results), 4) if results else 0.0,
        "answerable_cases": len(answerable),
        "answerable_retrieval_hit_rate": round(sum(item.get("retrieval_hit") is True for item in answerable) / len(answerable), 4) if answerable else None,
        "refusal_cases": len(refusals),
        "retrieval_refusal_filter_rate": retrieval_refusal_filter_rate,
        "correct_refusal_rate": correct_refusal_rate,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="运行法律 RAG 回归测评")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES_PATH)
    parser.add_argument("--mode", choices=["retrieval", "full"], default="retrieval")
    parser.add_argument("--case", action="append", dest="case_ids", help="只运行指定 id；可重复传入")
    parser.add_argument("--limit", type=int, help="最多运行前 N 题")
    parser.add_argument("--dry-run", action="store_true", help="仅校验评测集，不调用模型、不生成报告")
    parser.add_argument("--report", type=Path, help="报告输出路径")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit 必须大于 0")
    cases_path = args.cases if args.cases.is_absolute() else PROJECT_ROOT / args.cases
    try:
        cases = load_cases(cases_path)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"评测集无效：{error}")
        return 2
    if args.case_ids:
        allowed = set(args.case_ids)
        cases = [case for case in cases if case["id"] in allowed]
        unknown = allowed - {case["id"] for case in cases}
        if unknown:
            print(f"评测集无效：不存在的 case id：{', '.join(sorted(unknown))}")
            return 2
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        print("评测集无效：没有可运行的问题")
        return 2
    if args.dry_run:
        print(f"评测集校验通过：{len(cases)} 题；模式：{args.mode}；不会调用模型。")
        return 0

    settings = load_legal_rag_settings()
    if args.mode == "full":
        agent = LegalKnowledgeRagAgent(settings)
        retriever = None
    else:
        agent = None
        retriever = VerifiedRetriever(settings, FaissRetriever(settings), BailianReranker(settings))
    results: list[dict[str, Any]] = []
    for number, case in enumerate(cases, start=1):
        print(f"[{number}/{len(cases)}] {case['id']}")
        try:
            if agent is not None:
                answer = agent.run(case["question"])
                result = score_case(case, evidence=answer.evidence, attempts=answer.retrieval_attempts, full_result=answer)
            else:
                evidence, attempts = retriever.retrieve(case["question"])
                result = score_case(case, evidence=evidence, attempts=attempts)
        except Exception as error:
            result = {"id": case["id"], "question": case["question"], "answerable": case["answerable"], "status": "error", "error_type": type(error).__name__, "error_message": "模型或检索服务调用失败；请检查配置、网络和模型权限。"}
        results.append(result)
    summary = summarize(results, mode=args.mode)
    report = {"created_at": datetime.now(timezone.utc).isoformat(), "cases_path": str(cases_path), "summary": summary, "results": results}
    report_path = args.report or DEFAULT_REPORT_DIR / f"rag_evaluation_{args.mode}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    if not report_path.is_absolute():
        report_path = PROJECT_ROOT / report_path
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n测评摘要：")
    print(f"测评模式：{summary['mode']}")
    print(f"总题数：{summary['total_cases']}")
    print(f"通过题数：{summary['passed_cases']}")
    print(f"通过率：{summary['pass_rate']:.2%}")
    print(f"应回答题数：{summary['answerable_cases']}")
    if summary["answerable_retrieval_hit_rate"] is not None:
        print(f"应回答问题检索命中率：{summary['answerable_retrieval_hit_rate']:.2%}")
    print(f"应拒答题数：{summary['refusal_cases']}")
    if summary["retrieval_refusal_filter_rate"] is not None:
        print(f"检索阶段正确拒答率：{summary['retrieval_refusal_filter_rate']:.2%}")
    if summary["correct_refusal_rate"] is not None:
        label = "最终正确拒答率" if summary["mode"] == "full" else "正确拒答率"
        print(f"{label}：{summary['correct_refusal_rate']:.2%}")
    print(f"报告已写入：{report_path}")
    return 0 if report["summary"]["passed_cases"] == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
