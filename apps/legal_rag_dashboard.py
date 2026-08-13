"""法律知识库 RAG 的 Streamlit 可视化分析页面。"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _result_history_row(question: str, result: Any) -> dict[str, object]:
    """保存可分析的问答审计摘要，不保存 API Key。"""
    return {
        "时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "问题": question,
        "依据校验": "通过" if result.grounded else "拒答",
        "检索次数": len(result.retrieval_attempts),
        "证据块数": len(result.evidence),
        "引用数": len(result.citations),
        "拒答原因": result.rejection_reason or "",
    }


def _attempt_rows(result: Any) -> list[dict[str, object]]:
    return [
        {
            "尝试": item.attempt,
            "检索问题": item.query,
            "候选块数": item.candidate_count,
            "结果": "通过" if item.accepted else "未通过",
            "Verifier 说明": item.reason,
        }
        for item in result.retrieval_attempts
    ]


def _evidence_rows(result: Any) -> list[dict[str, object]]:
    return [
        {
            "chunk_id": item.chunk_id,
            "章节": " > ".join(item.heading_path),
            "向量相似度": item.vector_score,
            "重排分数": item.rerank_score,
            "字符数": len(item.text),
            "正文预览": item.text[:240] + ("…" if len(item.text) > 240 else ""),
        }
        for item in result.evidence
    ]


def main() -> None:
    try:
        import pandas as pd
        import streamlit as st
    except ImportError as error:
        raise SystemExit("缺少 streamlit 或 pandas，请先安装项目依赖。") from error

    from legal_rag import LegalKnowledgeRagAgent, load_legal_rag_settings
    from legal_rag.exceptions import LegalRagError

    st.set_page_config(page_title="法律知识库 RAG", page_icon="⚖️", layout="wide")
    st.title("⚖️ 法律知识库智慧问答")
    st.caption("仅在点击“开始问答”后调用模型；所有回答必须通过知识块引用与依据校验。")

    if "rag_history" not in st.session_state:
        st.session_state.rag_history = []
    if "rag_last_result" not in st.session_state:
        st.session_state.rag_last_result = None
    if "rag_last_question" not in st.session_state:
        st.session_state.rag_last_question = ""

    @st.cache_resource(show_spinner=False)
    def get_agent() -> LegalKnowledgeRagAgent:
        return LegalKnowledgeRagAgent(load_legal_rag_settings())

    with st.sidebar:
        st.header("运行说明")
        st.markdown(
            """- 先向量召回候选块，再使用 Reranker 重排。
- 前置 Verifier 不通过时会在上限内重试。
- 生成答案须引用 `chunk_id`，并经过后置 Verifier。
- 任一环节失败均安全拒答。"""
        )
        if st.button("清空本页历史", use_container_width=True):
            st.session_state.rag_history = []
            st.session_state.rag_last_result = None
            st.rerun()

    with st.form("legal-question-form", clear_on_submit=False):
        question = st.text_area(
            "法律问题",
            value=st.session_state.rag_last_question,
            placeholder="例如：著作权案件中如何确定管辖法院？",
            height=100,
        )
        submitted = st.form_submit_button("开始问答", type="primary", use_container_width=True)

    if submitted:
        question = question.strip()
        if not question:
            st.warning("请输入法律问题。")
        else:
            st.session_state.rag_last_question = question
            try:
                with st.spinner("正在检索、重排并校验回答依据…"):
                    result = get_agent().run(question)
                st.session_state.rag_last_result = result
                st.session_state.rag_history.append(_result_history_row(question, result))
            except LegalRagError as error:
                st.error(f"RAG 初始化或检索失败：{error}")
            except Exception:
                st.error("问答服务暂时不可用；未展示内部异常细节。")

    result = st.session_state.rag_last_result
    if result is not None:
        st.subheader("回答")
        if result.grounded:
            st.success("依据校验通过")
        else:
            st.warning(f"已安全拒答：{result.rejection_reason or '依据不足'}")
        st.markdown(result.answer)

        metric_a, metric_b, metric_c, metric_d = st.columns(4)
        metric_a.metric("依据校验", "通过" if result.grounded else "拒答")
        metric_b.metric("检索次数", len(result.retrieval_attempts))
        metric_c.metric("证据块数", len(result.evidence))
        metric_d.metric("有效引用", len(result.citations))

        st.subheader("检索与 Verifier 轨迹")
        attempts = _attempt_rows(result)
        if attempts:
            st.dataframe(pd.DataFrame(attempts), use_container_width=True, hide_index=True)
        else:
            st.info("本次未执行检索。")

        st.subheader("实际进入提示词的证据")
        evidence = _evidence_rows(result)
        if evidence:
            st.dataframe(pd.DataFrame(evidence), use_container_width=True, hide_index=True)
        else:
            st.info("没有证据块进入提示词。")

    st.divider()
    st.subheader("本次会话回答数据")
    history = pd.DataFrame(st.session_state.rag_history)
    if history.empty:
        st.info("尚无问答记录。")
        return
    summary = history["依据校验"].value_counts().rename_axis("状态").to_frame("次数")
    left, right = st.columns([1, 2])
    with left:
        st.bar_chart(summary)
    with right:
        st.dataframe(history, use_container_width=True, hide_index=True)
    st.download_button(
        "下载本次会话审计摘要 CSV",
        data=history.to_csv(index=False).encode("utf-8-sig"),
        file_name="legal_rag_session_audit.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
