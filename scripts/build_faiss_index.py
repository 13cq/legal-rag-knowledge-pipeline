"""使用百炼 text-embedding-v4 为法律知识块构建 Faiss 索引。"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from dotenv import load_dotenv
from openai import APIConnectionError, APIError, OpenAI


PROJECT_ROOT = Path(__file__).resolve().parent.parent
BATCH_SIZE = 10


def embedding_text(item: dict[str, Any]) -> str:
    """使用标题路径与正文构造嵌入输入，不改写正文。"""
    path = " > ".join(item.get("heading_path", []))
    return f"文档：{item.get('document_title', '')}\n章节：{path}\n正文：\n{item['text']}"


def build_faiss_index(
    input_path: Path,
    index_path: Path,
    metadata_path: Path,
    manifest_path: Path,
    *,
    api_key: str,
    base_url: str,
    model: str,
    dimensions: int,
    batch_size: int = BATCH_SIZE,
) -> dict[str, object]:
    """为一个 JSONL 文件建立完整、归一化的余弦 Faiss 索引。"""
    items = [json.loads(line) for line in input_path.read_text(encoding="utf-8").splitlines() if line]
    if not items or any(not isinstance(item.get("text"), str) or not item["text"].strip() for item in items):
        raise RuntimeError("知识块为空或缺少 text 字段")
    client = OpenAI(api_key=api_key, base_url=base_url, timeout=60.0)
    vectors: list[list[float]] = []
    for start in range(0, len(items), batch_size):
        try:
            response = client.embeddings.create(
                model=model,
                input=[embedding_text(item) for item in items[start : start + batch_size]],
                dimensions=dimensions,
                encoding_format="float",
            )
        except APIConnectionError as error:
            raise RuntimeError("无法连接百炼嵌入服务；请检查网络、TLS 和 BAILIAN_BASE_URL") from error
        except APIError as error:
            raise RuntimeError("百炼嵌入请求失败；请检查模型权限与配置") from error
        vectors.extend(entry.embedding for entry in sorted(response.data, key=lambda entry: entry.index))
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.shape != (len(items), dimensions):
        raise RuntimeError(f"嵌入维度异常: {matrix.shape}")
    faiss.normalize_L2(matrix)
    index = faiss.IndexFlatIP(dimensions)
    index.add(matrix)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))
    with metadata_path.open("w", encoding="utf-8", newline="\n") as handle:
        for faiss_id, item in enumerate(items):
            handle.write(json.dumps({"faiss_id": faiss_id, **item}, ensure_ascii=False) + "\n")
    manifest = {
        "model": model,
        "dimensions": dimensions,
        "metric": "cosine_similarity_via_l2_normalized_inner_product",
        "record_count": len(items),
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "index_file": index_path.name,
        "metadata_file": metadata_path.name,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def _env_path(name: str, default: str) -> Path:
    value = os.getenv(name, default)
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def main() -> None:
    """保持原有命令行行为，按项目根目录 .env 构建索引。"""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    api_key, base_url = os.getenv("DASHSCOPE_API_KEY"), os.getenv("BAILIAN_BASE_URL")
    if not api_key or not base_url:
        raise RuntimeError("缺少 DASHSCOPE_API_KEY 或 BAILIAN_BASE_URL")
    index_path = _env_path("FAISS_INDEX_PATH", "legal_knowledge_base/faiss/index.faiss")
    manifest = build_faiss_index(
        _env_path("LEGAL_KB_CHUNKS_PATH", "legal_knowledge_base/chunks_restructured.jsonl"),
        index_path,
        _env_path("FAISS_METADATA_PATH", "legal_knowledge_base/faiss/metadata.jsonl"),
        index_path.parent / "manifest.json",
        api_key=api_key,
        base_url=base_url,
        model=os.getenv("EMBEDDING_MODEL", "text-embedding-v4"),
        dimensions=int(os.getenv("EMBEDDING_DIMENSIONS", "1024")),
    )
    print(f"已构建 Faiss 索引：{manifest['record_count']} 条，{manifest['dimensions']} 维。")


if __name__ == "__main__":
    main()
