"""查询法律知识库的 Faiss 索引并显示可追溯结果。"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import faiss
import numpy as np
from dotenv import load_dotenv
from openai import APIConnectionError, APIError, OpenAI


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)
FAISS_DIR = PROJECT_ROOT / "legal_knowledge_base" / "faiss"


def embed_query(question: str, *, model: str, dimensions: int) -> np.ndarray:
    """使用与索引一致的百炼模型生成并归一化查询向量。"""
    api_key, base_url = os.getenv("DASHSCOPE_API_KEY"), os.getenv("BAILIAN_BASE_URL")
    if not api_key or not base_url:
        raise RuntimeError("缺少 DASHSCOPE_API_KEY 或 BAILIAN_BASE_URL")
    try:
        response = OpenAI(api_key=api_key, base_url=base_url, timeout=60.0).embeddings.create(
            model=model, input=question, dimensions=dimensions, encoding_format="float"
        )
    except APIConnectionError as error:
        raise RuntimeError("无法连接百炼嵌入服务；请检查网络、代理和 TLS 配置") from error
    except APIError as error:
        raise RuntimeError("百炼嵌入请求失败；请检查模型权限与配置") from error
    vector = np.asarray([response.data[0].embedding], dtype=np.float32)
    faiss.normalize_L2(vector)
    return vector


def search(question: str, *, top_k: int) -> list[dict[str, object]]:
    """返回按余弦相似度排序的知识块及其完整来源元数据。"""
    manifest = json.loads((FAISS_DIR / "manifest.json").read_text(encoding="utf-8"))
    metadata = [json.loads(line) for line in (FAISS_DIR / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if line]
    index = faiss.read_index(str(FAISS_DIR / "index.faiss"))
    if len(metadata) != index.ntotal:
        raise RuntimeError("Faiss 索引与元数据数量不一致")
    scores, ids = index.search(embed_query(question, model=manifest["model"], dimensions=manifest["dimensions"]), min(top_k, index.ntotal))
    return [{**metadata[int(faiss_id)], "score": float(score)} for score, faiss_id in zip(scores[0], ids[0]) if faiss_id >= 0]


def main() -> int:
    """解析命令行参数并打印可人工核查的检索结果。"""
    parser = argparse.ArgumentParser(description="法律知识库 Faiss 检索")
    parser.add_argument("question", help="待检索的法律问题")
    parser.add_argument("--top-k", type=int, default=5, help="返回条数，默认 5")
    parser.add_argument("--json", action="store_true", help="输出完整 JSON")
    args = parser.parse_args()
    if args.top_k <= 0:
        parser.error("--top-k 必须大于 0")
    results = search(args.question, top_k=args.top_k)
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0
    print(f"问题：{args.question}\n返回 {len(results)} 条结果\n")
    for rank, item in enumerate(results, start=1):
        path = " > ".join(item.get("heading_path", []))
        text = str(item["text"]).replace("\n", " ")
        print(f"[{rank}] 相似度：{item['score']:.4f}")
        print(f"章节：{path}")
        print(f"来源：{item['chunk_id']}")
        print(f"片段：{text[:350]}{'…' if len(text) > 350 else ''}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
