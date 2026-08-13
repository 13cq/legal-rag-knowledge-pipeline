# Legal RAG Knowledge Pipeline

法律文档知识库构建与证据约束型 RAG 原型。支持 Markdown/Word 文档清洗、正文截取、标题优先切分、向量化、Faiss 检索、重排序、检索前验证与回答后依据校验。

## 核心流程

```text
文档清洗与正文截取 → Chunk 切分与精确去重 → Embedding → Faiss 索引
→ 向量召回 → qwen3-rerank → 相关性验证/有限重试 → 带引用回答 → 依据校验或拒答
```

系统对知识库范围外问题、低相关检索结果、缺少有效引用或答案验证失败的情况按安全策略拒答。

## 安装与测试

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
```

## 构建知识库

复制 `.env.example` 为 `.env` 并填写 API 配置后，可对 Markdown、TXT 或 DOCX 建库：

```powershell
python scripts/build_knowledge_base.py path/to/document.md --output legal_knowledge_base/demo --body-start-pattern "第一章"
```

将生成的索引路径配置到 `.env` 后运行问答：

```powershell
python examples/run_legal_rag.py "著作权案件可以在哪个法院起诉？" --show-evidence
```

可视化页面：

```powershell
python -m streamlit run apps/legal_rag_dashboard.py
```

## 数据与授权

本仓库不包含原始法律书籍、清洗全文、Chunk、Faiss 索引、API Key 或实际问答日志。使用者应仅导入具有数字化、检索和再分发授权的文档。输出不构成法律意见。
