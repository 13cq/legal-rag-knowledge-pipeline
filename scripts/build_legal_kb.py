"""将法律 Markdown 制作为可交付、可复现的知识库数据包。"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


SOURCE = Path(r"E:\LexLeo\著作权法原理解读与审判实务_知识库清理版.md")
OUTPUT = Path("legal_knowledge_base")
MAX_CHARS = 1_800
OVERLAP_CHARS = 180


def clean_markdown(text: str) -> str:
    """做保守格式清理：去除行尾空白并将连续空行限制为两个。"""
    lines = [line.rstrip().replace("\u00a0", " ") for line in text.splitlines()]
    result: list[str] = []
    blank_count = 0
    for line in lines:
        if not line:
            blank_count += 1
            if blank_count <= 2:
                result.append("")
        else:
            blank_count = 0
            result.append(line)
    return "\n".join(result).strip() + "\n"


def extract_main_body(markdown: str) -> str:
    """从第一章开始保留书籍正文，排除序、编委会和目录等前置材料。"""
    match = re.search(r"(?m)^#\s+第一章", markdown)
    if match is None:
        raise ValueError("未找到第一章标题，无法安全截取正文")
    return markdown[match.start() :]


def heading_path(headings: list[str | None]) -> list[str]:
    """返回当前层级标题路径，排除未定义层级。"""
    return [heading for heading in headings if heading]


def split_section(content: str) -> list[str]:
    """优先在段落边界拆分过长章节，并保留小段重叠上下文。"""
    if len(content) <= MAX_CHARS:
        return [content]
    paragraphs = re.split(r"(?<=\n)\n+", content)
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if current and len(current) + len(paragraph) + 2 > MAX_CHARS:
            chunks.append(current.strip())
            current = current[-OVERLAP_CHARS:] + "\n\n" + paragraph
        else:
            current = (current + "\n\n" + paragraph).strip()
        while len(current) > MAX_CHARS:
            chunks.append(current[:MAX_CHARS].strip())
            current = current[MAX_CHARS - OVERLAP_CHARS :]
    if current.strip():
        chunks.append(current.strip())
    return chunks


def build_chunks(markdown: str) -> tuple[list[dict[str, object]], Counter[int]]:
    """按 Markdown 标题建立可追溯分块，不改写法律正文。"""
    headings: list[str | None] = [None] * 6
    sections: list[tuple[list[str], str]] = []
    buffer: list[str] = []
    for line in markdown.splitlines():
        match = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
        if match:
            if buffer:
                sections.append((heading_path(headings), "\n".join(buffer).strip()))
                buffer = []
            level, title = len(match.group(1)), match.group(2)
            headings[level - 1] = title
            for index in range(level, 6):
                headings[index] = None
            buffer.append(line)
        else:
            buffer.append(line)
    if buffer:
        sections.append((heading_path(headings), "\n".join(buffer).strip()))

    chunks: list[dict[str, object]] = []
    levels: Counter[int] = Counter()
    for path, section in sections:
        levels[len(path)] += 1
        for part in split_section(section):
            chunks.append({
                "chunk_id": f"copyright-practice-{len(chunks) + 1:06d}",
                "document_title": "著作权法原理解读与审判实务",
                "heading_path": path,
                "section_title": path[-1] if path else None,
                "content": part,
                "source_file": SOURCE.name,
                "chunk_index": len(chunks),
            })
    return chunks, levels


def main() -> None:
    """生成全部知识库交付文件并做基础 JSON 可读性验证。"""
    raw = SOURCE.read_text(encoding="utf-8")
    cleaned = extract_main_body(clean_markdown(raw))
    chunks, levels = build_chunks(cleaned)
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "source_cleaned.md").write_text(cleaned, encoding="utf-8")
    with (OUTPUT / "chunks.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    metadata = {
        "document_title": "著作权法原理解读与审判实务",
        "source_file": SOURCE.name,
        "source_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        "encoding": "utf-8",
        "content_scope": "main_body_from_第一章",
        "chunk_count": len(chunks),
        "chunking": {"strategy": "markdown_heading_then_paragraph", "max_chars": MAX_CHARS, "overlap_chars": OVERLAP_CHARS},
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (OUTPUT / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = f"""# 知识库清洗与切分报告

## 处理范围

- 源文件：`{SOURCE.name}`（只读，未修改）
- 编码：UTF-8
- 正文范围：从 `# 第一章` 开始；已排除书名、序、编辑委员会和目录等前置材料
- 清理规则：移除行尾空白、替换不间断空格、连续空行最多保留两个
- 切分规则：Markdown 标题优先；过长章节按段落切分；最大 {MAX_CHARS} 字符，相邻块最多重叠 {OVERLAP_CHARS} 字符

## 结果

- 清洗后字符数：{len(cleaned):,}
- 知识块数：{len(chunks):,}
- 标题层级区段数：{dict(sorted(levels.items()))}
- JSONL：每行一个可独立导入的知识块；所有块保留 `heading_path` 与 `chunk_id`。

## 使用限制

本数据包保留原书观点和表述，不构成法律意见。导入公司系统前，请确认内部数字化、检索和 Agent 使用授权。
"""
    (OUTPUT / "quality_report.md").write_text(report, encoding="utf-8")
    read_back = [json.loads(line) for line in (OUTPUT / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(read_back) == len(chunks)


if __name__ == "__main__":
    main()
