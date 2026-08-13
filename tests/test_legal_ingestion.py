"""知识库增量入库的纯离线测试。"""

from __future__ import annotations

from legal_rag.ingestion import clean_markdown, extract_main_body, make_chunks, merge_chunks, source_digest


def test_cleaning_and_main_body_extraction_remove_preface() -> None:
    raw = "\ufeff序言  \n\n\n目录\n\n# 第一章 总则\n\n正文内容\u00a0\n"

    cleaned = clean_markdown(raw)
    body = extract_main_body(cleaned, "第一章")

    assert "序言" not in body
    assert body.startswith("# 第一章 总则")
    assert "正文内容" in body


def test_make_chunks_preserves_traceability_and_heading_path() -> None:
    raw = "# 第一章 总则\n\n第一段。\n\n## 第一节 范围\n\n第二段。"
    chunks = make_chunks(
        raw,
        document_title="测试法规",
        source_file="test.md",
        source_sha256=source_digest(raw),
        max_chars=100,
        overlap_chars=10,
    )

    assert len(chunks) == 2
    assert chunks[0]["chunk_id"].startswith("legal-")
    assert chunks[1]["heading_path"] == ["第一章 总则", "第一节 范围"]
    assert chunks[0]["source_file"] == "test.md"
    assert chunks[0]["text"]


def test_merge_replaces_same_source_and_removes_exact_duplicates() -> None:
    existing = [
        {"chunk_id": "old", "source_file": "new.md", "text": "旧版本"},
        {"chunk_id": "keep", "source_file": "keep.md", "text": "保留内容"},
    ]
    incoming = [
        {"chunk_id": "new-1", "source_file": "new.md", "text": "新内容"},
        {"chunk_id": "new-2", "source_file": "new.md", "text": "保留内容"},
    ]

    merged, replaced, duplicates = merge_chunks(existing, incoming, replace_source_file="new.md")

    assert replaced == 1
    assert duplicates == 1
    assert [item["chunk_id"] for item in merged] == ["keep", "new-1"]
