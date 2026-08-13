"""将 Markdown/Word 文档安全构建为可被法律 RAG 使用的 Faiss 知识库。"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW_VERSION = "1.0"
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


@dataclass(frozen=True)
class BuildOptions:
    """单次构建的确定性参数。"""

    output_dir: Path
    title: str | None = None
    body_start_pattern: str | None = None
    max_chars: int = 1800
    overlap_chars: int = 180
    embedding_model: str = "text-embedding-v4"
    embedding_dimensions: int = 1024
    embedding_batch_size: int = 10
    skip_embedding: bool = False


@dataclass(frozen=True)
class BuildSummary:
    """构建完成后的非敏感审计摘要。"""

    output_dir: Path
    source_count: int
    chunk_count: int
    duplicate_chunks_removed: int
    vectorized: bool
    dimensions: int | None


def clean_markdown(markdown: str) -> str:
    """保守地清理不可见字符、行尾空白、全角空格和过多空行。"""
    normalized = markdown.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\ufeff", "").replace("\u200b", "").replace("\u00a0", " ").replace("\u3000", " ")
    lines = [line.rstrip() for line in normalized.split("\n")]
    output: list[str] = []
    blanks = 0
    for line in lines:
        if not line.strip():
            blanks += 1
            if blanks <= 1:
                output.append("")
        else:
            blanks = 0
            output.append(line)
    return "\n".join(output).strip() + "\n"


def read_source(path: Path) -> str:
    """读取 Markdown 或 DOCX，并将 Word 标题样式映射为 Markdown 标题。"""
    suffix = path.suffix.lower()
    if suffix in {".md", ".markdown", ".txt"}:
        return path.read_text(encoding="utf-8-sig")
    if suffix != ".docx":
        raise ValueError(f"不支持的输入格式：{path.suffix}；仅支持 .md、.markdown、.txt、.docx")
    try:
        from docx import Document
    except ImportError as error:
        raise RuntimeError("处理 .docx 需要 python-docx 依赖") from error
    document = Document(path)
    lines: list[str] = []
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        style_name = paragraph.style.name if paragraph.style is not None else ""
        heading_match = re.search(r"(?:Heading|标题)\s*([1-6])", style_name, re.IGNORECASE)
        if heading_match:
            lines.append("#" * int(heading_match.group(1)) + " " + text)
        else:
            lines.append(text)
    if not lines:
        raise ValueError(f"Word 文档未读取到可用正文：{path.name}")
    return "\n\n".join(lines)


def extract_main_body(markdown: str, pattern: str | None) -> str:
    """可选地从正文起始标题截取，避免序言或目录进入知识库。"""
    if not pattern:
        return markdown
    match = re.search(pattern, markdown, flags=re.MULTILINE)
    if match is None:
        raise ValueError(f"未找到正文起始模式：{pattern}；为避免混入前置噪声，构建已停止")
    return markdown[match.start() :]


def _split_long_text(text: str, *, max_chars: int, overlap_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    paragraphs = [piece.strip() for piece in re.split(r"\n\s*\n", text) if piece.strip()]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        candidate = paragraph if not current else f"{current}\n\n{paragraph}"
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            chunks.append(current)
            current = (current[-overlap_chars:] + "\n\n" + paragraph).strip()
        else:
            current = paragraph
        while len(current) > max_chars:
            chunks.append(current[:max_chars].strip())
            current = current[max_chars - overlap_chars :].strip()
    if current:
        chunks.append(current)
    return chunks


def _sections(markdown: str) -> Iterable[tuple[list[str], str]]:
    headings: list[str | None] = [None] * 6
    buffer: list[str] = []
    for line in markdown.splitlines():
        match = _HEADING_RE.match(line)
        if match:
            if buffer and "\n".join(buffer).strip():
                yield [heading for heading in headings if heading], "\n".join(buffer).strip()
            level, title = len(match.group(1)), match.group(2)
            headings[level - 1] = title
            for index in range(level, 6):
                headings[index] = None
            buffer = [line]
        else:
            buffer.append(line)
    if buffer and "\n".join(buffer).strip():
        yield [heading for heading in headings if heading], "\n".join(buffer).strip()


def build_chunks(source_markdowns: list[tuple[Path, str]], options: BuildOptions) -> tuple[list[dict[str, object]], int]:
    """按标题和段落切分多个来源，并移除完全重复的块。"""
    if options.max_chars <= 0 or not 0 <= options.overlap_chars < options.max_chars:
        raise ValueError("max_chars 必须大于 0，且 overlap_chars 必须小于 max_chars")
    chunks: list[dict[str, object]] = []
    seen_texts: set[str] = set()
    dropped = 0
    for path, markdown in source_markdowns:
        title = options.title or path.stem
        source_slug = re.sub(r"[^a-zA-Z0-9]+", "-", path.stem).strip("-").lower() or "document"
        for heading_path, section in _sections(markdown):
            for part in _split_long_text(section, max_chars=options.max_chars, overlap_chars=options.overlap_chars):
                text = part.strip()
                if not text or text in seen_texts:
                    dropped += 1
                    continue
                seen_texts.add(text)
                chunks.append(
                    {
                        "chunk_id": f"{source_slug}-{len(chunks) + 1:06d}",
                        "document_title": title,
                        "heading_path": heading_path,
                        "text": text,
                        "char_count": len(text),
                        "source_file": path.name,
                        "chunk_index": len(chunks),
                    }
                )
    if not chunks:
        raise ValueError("清理和切分后没有可向量化的知识块")
    return chunks, dropped


def embedding_text(item: dict[str, object]) -> str:
    """保持与现有 Faiss 检索一致的嵌入上下文格式。"""
    path = " > ".join(item.get("heading_path", []))
    return f"文档：{item.get('document_title', '')}\n章节：{path}\n正文：\n{item['text']}"


def _load_embedder(options: BuildOptions) -> Callable[[list[str]], list[list[float]]]:
    """从项目根目录加载 .env，不覆盖系统环境变量，也不打印密钥。"""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    api_key, base_url = os.getenv("DASHSCOPE_API_KEY"), os.getenv("BAILIAN_BASE_URL")
    if not api_key or not base_url:
        raise RuntimeError("缺少 DASHSCOPE_API_KEY 或 BAILIAN_BASE_URL")
    try:
        from openai import APIConnectionError, APIError, OpenAI
    except ImportError as error:
        raise RuntimeError("缺少 openai 依赖") from error
    client = OpenAI(api_key=api_key, base_url=base_url, timeout=60.0)

    def embed(texts: list[str]) -> list[list[float]]:
        try:
            response = client.embeddings.create(
                model=options.embedding_model,
                input=texts,
                dimensions=options.embedding_dimensions,
                encoding_format="float",
            )
        except APIConnectionError as error:
            raise RuntimeError("无法连接嵌入服务，请检查网络、代理和 TLS 配置") from error
        except APIError as error:
            raise RuntimeError("嵌入请求失败，请检查模型权限和配置") from error
        return [entry.embedding for entry in sorted(response.data, key=lambda entry: entry.index)]

    return embed


def _write_jsonl(path: Path, rows: Iterable[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _build_faiss(
    chunks: list[dict[str, object]], options: BuildOptions, output_dir: Path, embedder: Callable[[list[str]], list[list[float]]]
) -> None:
    vectors: list[list[float]] = []
    for start in range(0, len(chunks), options.embedding_batch_size):
        batch = [embedding_text(item) for item in chunks[start : start + options.embedding_batch_size]]
        vectors.extend(embedder(batch))
    matrix = np.asarray(vectors, dtype=np.float32)
    expected = (len(chunks), options.embedding_dimensions)
    if matrix.shape != expected:
        raise RuntimeError(f"嵌入向量维度异常：得到 {matrix.shape}，预期 {expected}")
    faiss.normalize_L2(matrix)
    faiss_dir = output_dir / "faiss"
    faiss_dir.mkdir()
    index = faiss.IndexFlatIP(options.embedding_dimensions)
    index.add(matrix)
    faiss.write_index(index, str(faiss_dir / "index.faiss"))
    _write_jsonl(faiss_dir / "metadata.jsonl", [{"faiss_id": number, **chunk} for number, chunk in enumerate(chunks)])
    (faiss_dir / "manifest.json").write_text(
        json.dumps(
            {
                "model": options.embedding_model,
                "dimensions": options.embedding_dimensions,
                "metric": "cosine_similarity_via_l2_normalized_inner_product",
                "record_count": len(chunks),
                "input_sha256": hashlib.sha256((output_dir / "chunks.jsonl").read_bytes()).hexdigest(),
                "created_at": datetime.now(timezone.utc).isoformat(),
                "index_file": "index.faiss",
                "metadata_file": "metadata.jsonl",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def build_knowledge_base(
    source_paths: list[Path], options: BuildOptions, *, embedder: Callable[[list[str]], list[list[float]]] | None = None
) -> BuildSummary:
    """执行清理、正文截取、切分、质量检查及可选的 Faiss 向量化。"""
    paths = [path.resolve() for path in source_paths]
    if not paths or any(not path.is_file() for path in paths):
        raise ValueError("至少指定一个存在的源文件")
    output_dir = options.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"输出目录已存在且非空：{output_dir}；请使用新的目录，避免覆盖已有知识库")
    output_dir.mkdir(parents=True, exist_ok=True)
    cleaned_sources: list[tuple[Path, str]] = []
    source_dir = output_dir / "sources"
    source_dir.mkdir()
    for path in paths:
        cleaned = extract_main_body(clean_markdown(read_source(path)), options.body_start_pattern)
        cleaned_sources.append((path, cleaned))
        (source_dir / f"{path.stem}_cleaned.md").write_text(cleaned, encoding="utf-8")
    chunks, dropped = build_chunks(cleaned_sources, options)
    _write_jsonl(output_dir / "chunks.jsonl", chunks)
    vectorized = not options.skip_embedding
    if vectorized:
        _build_faiss(chunks, options, output_dir, embedder or _load_embedder(options))
    metadata = {
        "workflow_version": WORKFLOW_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sources": [{"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in paths],
        "chunk_count": len(chunks),
        "duplicate_chunks_removed": dropped,
        "options": {key: str(value) if isinstance(value, Path) else value for key, value in asdict(options).items()},
        "vectorized": vectorized,
    }
    (output_dir / "build_manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = "\n".join(
        [
            "# 知识库构建报告",
            "",
            f"- 来源文件：{len(paths)} 个",
            f"- 知识块：{len(chunks)} 条",
            f"- 去除完全重复块：{dropped} 条",
            f"- 向量化：{'已完成' if vectorized else '已跳过'}",
            f"- 输出目录：`{output_dir}`",
            "- 原始文件只读；未记录或输出 API Key。",
        ]
    )
    (output_dir / "build_report.md").write_text(report + "\n", encoding="utf-8")
    return BuildSummary(output_dir, len(paths), len(chunks), dropped, vectorized, options.embedding_dimensions if vectorized else None)
