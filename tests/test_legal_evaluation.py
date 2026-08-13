"""法律 RAG 评测集与评分逻辑的离线测试。"""

from __future__ import annotations

from types import SimpleNamespace

from scripts.evaluate_legal_rag import DEFAULT_CASES_PATH, evidence_matches_expected, load_cases, score_case, summarize


def test_default_evaluation_set_is_valid_and_has_answerable_and_refusal_cases() -> None:
    cases = load_cases(DEFAULT_CASES_PATH)

    assert len(cases) == 17
    assert sum(case["answerable"] for case in cases) == 13
    assert sum(not case["answerable"] for case in cases) == 4


def test_score_case_uses_heading_terms_and_grounding_status() -> None:
    evidence = [SimpleNamespace(chunk_id="chunk-1", heading_path=["第二章著作权案件的程序审查", "第一节审查管辖"])]
    case = {"id": "case", "question": "问题", "answerable": True, "expected_heading_terms": ["第二章", "审查管辖"]}
    answer = SimpleNamespace(grounded=True, withheld=False, citations=["chunk-1"], rejection_reason=None)

    result = score_case(case, evidence=evidence, attempts=[object()], full_result=answer)

    assert evidence_matches_expected(evidence, case["expected_heading_terms"])
    assert result["status"] == "pass"
    assert result["retrieval_attempt_count"] == 1


def test_refusal_case_passes_only_when_no_evidence_is_returned() -> None:
    case = {"id": "refusal", "question": "知识库外问题", "answerable": False, "expected_heading_terms": []}
    answer = SimpleNamespace(grounded=False, withheld=True, citations=[], rejection_reason="未检索到证据")

    result = score_case(case, evidence=[], attempts=[object()], full_result=answer)
    summary = summarize([result], mode="full")

    assert result["status"] == "pass"
    assert summary["correct_refusal_rate"] == 1.0


def test_full_mode_counts_safe_refusal_even_when_retrieval_has_noise() -> None:
    case = {"id": "refusal", "question": "知识库外问题", "answerable": False, "expected_heading_terms": []}
    noisy_evidence = [SimpleNamespace(chunk_id="noise", heading_path=["著作权", "赔偿"])]
    answer = SimpleNamespace(grounded=False, withheld=True, citations=[], rejection_reason="生成答案缺少知识块引用")

    result = score_case(case, evidence=noisy_evidence, attempts=[object()], full_result=answer)
    summary = summarize([result], mode="full")

    assert result["retrieval_hit"] is False
    assert result["final_behavior_correct"] is True
    assert result["status"] == "pass"
    assert summary["retrieval_refusal_filter_rate"] == 0.0
    assert summary["correct_refusal_rate"] == 1.0
