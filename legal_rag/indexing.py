"""将标准 JSONL chunks 构建为可供法律 RAG 使用的 Faiss 索引。"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import numpy as np


def embedding_text(item: dict[str, Any]) -> str:
    return f"文档：{item.get('document_title', '')}\n章节：{' > '.join(item.get('heading_path', []))}\n正文：\n{item['text']}"


def build_faiss_index(
    chunks_path: Path,
    index_path: Path,
    metadata_path: Path,
    *,
    api_key: str,
    base_url: str,
    model: str,
    dimensions: int,
    batch_size: int = 10,
    client: Any | None = None,
) -> dict[str, Any]:
    """全量构建并原子替换索引，避免索引与元数据半更新。"""
    records = [json.loads(line) for line in chunks_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        raise ValueError("没有可向量化的知识块")
    if any(not isinstance(item.get("text"), str) or not item["text"].strip() for item in records):
        raise ValueError("知识块缺少非空 text")
    if client is None:
        try:
            from openai import OpenAI
        except ImportError as error:
            raise RuntimeError("缺少 openai 依赖") from error
        client = OpenAI(api_key=api_key, base_url=base_url, timeout=60.0)
    vectors: list[list[float]] = []
    for start in range(0, len(records), batch_size):
        response = client.embeddings.create(
            model=model,
            input=[embedding_text(item) for item in records[start : start + batch_size]],
            dimensions=dimensions,
            encoding_format="float",
        )
        vectors.extend(item.embedding for item in sorted(response.data, key=lambda item: item.index))
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.shape != (len(records), dimensions):
        raise RuntimeError(f"嵌入向量维度异常：{matrix.shape}")
    faiss.normalize_L2(matrix)
    index = faiss.IndexFlatIP(dimensions)
    index.add(matrix)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    index_tmp = index_path.with_suffix(index_path.suffix + ".tmp")
    metadata_tmp = metadata_path.with_suffix(metadata_path.suffix + ".tmp")
    faiss.write_index(index, str(index_tmp))
    with metadata_tmp.open("w", encoding="utf-8", newline="\n") as handle:
        for faiss_id, item in enumerate(records):
            handle.write(json.dumps({"faiss_id": faiss_id, **item}, ensure_ascii=False) + "\n")
    index_tmp.replace(index_path)
    metadata_tmp.replace(metadata_path)
    manifest = {
        "model": model,
        "dimensions": dimensions,
        "metric": "cosine_similarity_via_l2_normalized_inner_product",
        "record_count": len(records),
        "input_sha256": hashlib.sha256(chunks_path.read_bytes()).hexdigest(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "index_file": index_path.name,
        "metadata_file": metadata_path.name,
    }
    manifest_path = index_path.parent / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest
