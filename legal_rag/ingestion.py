"""可复用的法律知识文档清洗、切分与合并能力。"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any


def read_document(path: Path) -> str:
    """读取 Markdown、文本或 Word 文档；不修改原始文件。"""
    suffix = path.suffix.lower()
    if suffix in {".md", ".markdown", ".txt"}:
        return path.read_text(encoding="utf-8")
    if suffix != ".docx":
        raise ValueError("仅支持 .md、.markdown、.txt 和 .docx 文档")
    try:
        from docx import Document
    except ImportError as error:
        raise RuntimeError("处理 .docx 需要 python-docx 依赖") from error
    document = Document(path)
    lines: list[str] = []
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if not text:
            lines.append("")
            continue
        style_name = (paragraph.style.name or "").lower()
        match = re.search(r"(?:heading|标题)\s*(\d+)", style_name, flags=re.IGNORECASE)
        lines.append(f"{'#' * min(int(match.group(1)), 6)} {text}" if match else text)
    return "\n".join(lines)


def clean_markdown(text: str) -> str:
    """保守清洗空白和不间断空格，不改写原文的法律表述。"""
    lines = [line.rstrip().replace("\u00a0", " ") for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    cleaned: list[str] = []
    blanks = 0
    for line in lines:
        if line:
            blanks = 0
            cleaned.append(line)
        else:
            blanks += 1
            if blanks <= 2:
                cleaned.append("")
    return "\n".join(cleaned).strip() + "\n"


def extract_main_body(markdown: str, start_heading: str | None) -> str:
    """从指定 Markdown 标题开始保留正文；未指定时保留全部清洗文本。"""
    if not start_heading:
        return markdown
    pattern = re.compile(rf"(?m)^#{{1,6}}\s+.*{re.escape(start_heading)}.*$")
    match = pattern.search(markdown)
    if match is None:
        raise ValueError(f"未找到正文起始标题：{start_heading}")
    return markdown[match.start() :]


def _heading_path(headings: list[str | None]) -> list[str]:
    return [item for item in headings if item]


def split_section(content: str, *, max_chars: int, overlap_chars: int) -> list[str]:
    """优先按段落切分；超长段落才按字符切分并保留有限重叠。"""
    if len(content) <= max_chars:
        return [content]
    paragraphs = re.split(r"\n{2,}", content)
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if current and len(current) + len(paragraph) + 2 > max_chars:
            chunks.append(current.strip())
            current = current[-overlap_chars:] + "\n\n" + paragraph
        else:
            current = f"{current}\n\n{paragraph}".strip()
        while len(current) > max_chars:
            chunks.append(current[:max_chars].strip())
            current = current[max_chars - overlap_chars :]
    if current.strip():
        chunks.append(current.strip())
    return chunks


def chunk_markdown(markdown: str, *, max_chars: int = 1800, overlap_chars: int = 180) -> list[tuple[list[str], str]]:
    """按 Markdown 标题组织 chunk，并保留每个块的标题路径。"""
    if max_chars <= 0 or overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("切分参数无效：max_chars 必须大于 overlap_chars，且 overlap_chars 不得为负")
    headings: list[str | None] = [None] * 6
    sections: list[tuple[list[str], str]] = []
    buffer: list[str] = []
    for line in markdown.splitlines():
        match = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
        if match:
            if buffer and "\n".join(buffer).strip():
                sections.append((_heading_path(headings), "\n".join(buffer).strip()))
            buffer = []
            level, title = len(match.group(1)), match.group(2)
            headings[level - 1] = title
            for index in range(level, len(headings)):
                headings[index] = None
        buffer.append(line)
    if buffer and "\n".join(buffer).strip():
        sections.append((_heading_path(headings), "\n".join(buffer).strip()))

    return [(path, part) for path, section in sections for part in split_section(section, max_chars=max_chars, overlap_chars=overlap_chars)]


def source_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_chunks(
    markdown: str,
    *,
    document_title: str,
    source_file: str,
    source_sha256: str,
    max_chars: int = 1800,
    overlap_chars: int = 180,
) -> list[dict[str, Any]]:
    """生成与现有 `chunks_restructured.jsonl` 兼容的、可追溯知识块。"""
    prefix = f"legal-{source_sha256[:12]}"
    rows: list[dict[str, Any]] = []
    for position, (path, text) in enumerate(chunk_markdown(markdown, max_chars=max_chars, overlap_chars=overlap_chars), start=1):
        rows.append(
            {
                "chunk_id": f"{prefix}-{position:06d}",
                "document_title": document_title,
                "chapter": path[0] if path else None,
                "section": path[1] if len(path) > 1 else None,
                "subsection": path[2] if len(path) > 2 else None,
                "heading_path": path,
                "text": text,
                "char_count": len(text),
                "source_file": source_file,
                "source_sha256": source_sha256,
                "chunk_index": position - 1,
            }
        )
    if not rows:
        raise ValueError("清洗后的文档没有可入库的正文")
    return rows


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def merge_chunks(
    existing: Iterable[dict[str, Any]],
    incoming: Iterable[dict[str, Any]],
    *,
    replace_source_file: str | None,
) -> tuple[list[dict[str, Any]], int, int]:
    """按来源替换旧版本，并对全库正文做精确去重。"""
    existing_rows = list(existing)
    retained = [item for item in existing_rows if item.get("source_file") != replace_source_file]
    removed = len(existing_rows) - len(retained)
    merged: list[dict[str, Any]] = []
    seen_texts: set[str] = set()
    duplicates = 0
    for item in [*retained, *incoming]:
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("知识块缺少非空 text 字段")
        fingerprint = hashlib.sha256(text.strip().encode("utf-8")).hexdigest()
        if fingerprint in seen_texts:
            duplicates += 1
            continue
        seen_texts.add(fingerprint)
        merged.append(item)
    ids = [str(item.get("chunk_id")) for item in merged]
    if len(ids) != len(set(ids)):
        raise ValueError("合并后 chunk_id 不唯一")
    return merged, removed, duplicates


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
