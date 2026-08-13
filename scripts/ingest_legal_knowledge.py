"""将新文档增量合并到当前法律 RAG 使用的知识库与 Faiss 索引。"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

from legal_rag.ingestion import (
    clean_markdown,
    extract_main_body,
    load_jsonl,
    make_chunks,
    merge_chunks,
    read_document,
    source_digest,
    write_jsonl,
)
from scripts.build_faiss_index import build_faiss_index


def _project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _paths_from_environment() -> tuple[Path, Path, Path]:
    return (
        _project_path(os.getenv("LEGAL_KB_CHUNKS_PATH", "legal_knowledge_base/chunks_restructured.jsonl")),
        _project_path(os.getenv("FAISS_INDEX_PATH", "legal_knowledge_base/faiss/index.faiss")),
        _project_path(os.getenv("FAISS_METADATA_PATH", "legal_knowledge_base/faiss/metadata.jsonl")),
    )


def ingest_document(
    source_path: Path,
    *,
    document_title: str | None = None,
    body_start_heading: str | None = None,
    max_chars: int = 1800,
    overlap_chars: int = 180,
    replace_existing_source: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """清洗并切分一份文档，成功向量化全库后原子更新当前知识库。"""
    source_path = source_path.resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"未找到输入文件：{source_path}")
    title = (document_title or source_path.stem).strip()
    if not title:
        raise ValueError("文档标题不能为空")

    raw = read_document(source_path)
    cleaned = extract_main_body(clean_markdown(raw), body_start_heading)
    if not any(line.startswith("#") for line in cleaned.splitlines()):
        cleaned = f"# {title}\n\n{cleaned}"
    digest = source_digest(raw)
    incoming = make_chunks(
        cleaned,
        document_title=title,
        source_file=source_path.name,
        source_sha256=digest,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )
    chunks_path, index_path, metadata_path = _paths_from_environment()
    existing = load_jsonl(chunks_path)
    merged, replaced_count, duplicate_count = merge_chunks(
        existing,
        incoming,
        replace_source_file=source_path.name if replace_existing_source else None,
    )
    report: dict[str, Any] = {
        "source_file": source_path.name,
        "source_sha256": digest,
        "document_title": title,
        "body_start_heading": body_start_heading,
        "cleaned_char_count": len(cleaned),
        "incoming_chunk_count": len(incoming),
        "replaced_chunk_count": replaced_count,
        "duplicate_chunk_count": duplicate_count,
        "total_chunk_count": len(merged),
        "chunks_path": str(chunks_path),
        "index_path": str(index_path),
        "dry_run": dry_run,
    }
    if dry_run:
        return report

    api_key, base_url = os.getenv("DASHSCOPE_API_KEY"), os.getenv("BAILIAN_BASE_URL")
    if not api_key or not base_url:
        raise RuntimeError("缺少 DASHSCOPE_API_KEY 或 BAILIAN_BASE_URL")

    chunks_path.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".legal-ingest-", dir=chunks_path.parent))
    try:
        staged_chunks = staging / chunks_path.name
        staged_index = staging / "faiss" / index_path.name
        staged_metadata = staging / "faiss" / metadata_path.name
        staged_manifest = staging / "faiss" / "manifest.json"
        write_jsonl(staged_chunks, merged)
        manifest = build_faiss_index(
            staged_chunks,
            staged_index,
            staged_metadata,
            staged_manifest,
            api_key=api_key,
            base_url=base_url,
            model=os.getenv("EMBEDDING_MODEL", "text-embedding-v4"),
            dimensions=int(os.getenv("EMBEDDING_DIMENSIONS", "1024")),
        )

        source_target = chunks_path.parent / "sources" / f"{digest[:12]}_{source_path.stem}.cleaned.md"
        staged_source = staging / source_target.name
        staged_source.write_text(cleaned, encoding="utf-8", newline="\n")
        history_path = chunks_path.parent / "ingestion_history.jsonl"
        history = load_jsonl(history_path)
        report["created_at"] = datetime.now(timezone.utc).isoformat()
        report["index_manifest"] = manifest
        staged_history = staging / history_path.name
        write_jsonl(staged_history, [*history, report])

        index_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        source_target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staged_chunks, chunks_path)
        os.replace(staged_index, index_path)
        os.replace(staged_metadata, metadata_path)
        os.replace(staged_manifest, index_path.parent / "manifest.json")
        os.replace(staged_source, source_target)
        os.replace(staged_history, history_path)
        report["cleaned_source_path"] = str(source_target)
        return report
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="增量入库：清洗、切分、合并、向量化并更新当前法律 RAG")
    parser.add_argument("source", help="待入库的 .md、.txt 或 .docx 文件")
    parser.add_argument("--title", help="文档标题；默认使用文件名")
    parser.add_argument("--body-start-heading", help="从包含该文字的 Markdown 标题开始保留正文，用于排除序言或目录")
    parser.add_argument("--max-chars", type=int, default=1800)
    parser.add_argument("--overlap-chars", type=int, default=180)
    parser.add_argument("--replace-existing-source", action=argparse.BooleanOptionalAction, default=True, help="同名来源文件替换旧版本，默认启用")
    parser.add_argument("--dry-run", action="store_true", help="仅预览；不写文件、不调用嵌入 API")
    args = parser.parse_args(argv)
    if args.max_chars <= 0 or args.overlap_chars < 0 or args.overlap_chars >= args.max_chars:
        parser.error("--max-chars 必须大于 --overlap-chars，且 overlap 不得为负")

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    try:
        report = ingest_document(
            Path(args.source),
            document_title=args.title,
            body_start_heading=args.body_start_heading,
            max_chars=args.max_chars,
            overlap_chars=args.overlap_chars,
            replace_existing_source=args.replace_existing_source,
            dry_run=args.dry_run,
        )
    except (OSError, RuntimeError, ValueError) as error:
        print(f"入库失败：{error}")
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
