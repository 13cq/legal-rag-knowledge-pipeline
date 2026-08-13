"""单命令执行知识库清理、切分、质量检查和 Faiss 向量化。"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from knowledge_pipeline import BuildOptions, build_knowledge_base


def _default_output(source: Path) -> Path:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", source.stem).strip("-").lower() or "knowledge-base"
    return PROJECT_ROOT / "knowledge_bases" / slug


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="构建可供法律 RAG 使用的独立知识库")
    parser.add_argument("sources", nargs="+", type=Path, help=".md、.txt 或 .docx 源文件")
    parser.add_argument("--output-dir", type=Path, help="新知识库输出目录（默认按第一个文件命名）")
    parser.add_argument("--title", help="写入每个 chunk 的文档标题")
    parser.add_argument("--body-start", help="正文起始标题的正则表达式；匹配不到即停止，防止序言混入")
    parser.add_argument("--max-chars", type=int, default=1800)
    parser.add_argument("--overlap-chars", type=int, default=180)
    parser.add_argument("--skip-embedding", action="store_true", help="仅生成清理版 Markdown 与 chunks，用于人工验收")
    args = parser.parse_args(argv)
    output_dir = args.output_dir or _default_output(args.sources[0])
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    try:
        summary = build_knowledge_base(
            args.sources,
            BuildOptions(
                output_dir=output_dir,
                title=args.title,
                body_start_pattern=args.body_start,
                max_chars=args.max_chars,
                overlap_chars=args.overlap_chars,
                skip_embedding=args.skip_embedding,
            ),
        )
    except (OSError, RuntimeError, ValueError) as error:
        print(f"构建失败：{error}")
        return 2
    print(f"知识库构建完成：{summary.chunk_count} 条 chunk；向量化：{'是' if summary.vectorized else '否'}")
    print(f"输出目录：{summary.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
