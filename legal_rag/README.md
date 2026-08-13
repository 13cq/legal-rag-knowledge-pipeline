# 法律知识库 RAG

该 Agent 使用本项目已构建的 Faiss 索引，并与金融数据清洗 Agent 相互独立。

运行前，仅需在项目根目录真实 `.env` 中确认已有百炼 API Key 和向量索引配置；可选 RAG 参数见根目录 `.env.example`，其中默认值可直接使用。不要提交真实 `.env`。

```powershell
python examples/run_legal_rag.py "著作权侵权案件可以在哪个法院起诉？" --show-evidence
```

执行链路：Faiss 召回候选 → `qwen3-rerank` 重排序 → 相关性阈值验证（不通过时最多重试 `RAG_MAX_RETRIEVAL_ATTEMPTS` 次）→ 有引用的生成 → 生成后依据验证。任一关卡不通过都会返回“当前知识库未检索到足够依据，无法据此作答。”，而不会输出未经证据支持的结论。

## 可视化页面

安装依赖后，在项目根目录执行：

```powershell
python -m streamlit run apps/legal_rag_dashboard.py
```

页面展示回答、引用、实际注入提示词的证据块、向量相似度、重排分数、检索/Verifier 轨迹，以及本次会话的通过率与可下载审计摘要。页面不会显示或导出 API Key。

## 新文档入库工作流

`knowledge_pipeline` 用于从多份文档新建一套独立知识库；以下增量命令用于把一份新文档合并到当前法律 RAG 正在使用的 `legal_knowledge_base`。

先预览（不写文件、不调用 API）：

```powershell
python scripts/ingest_legal_knowledge.py E:\incoming\新法规解读.md --title "新法规解读" --body-start-heading "第一章" --dry-run
```

确认 JSON 报告中的 chunk 数、去重数无误后，移除 `--dry-run`。该命令会清洗、截除序言/目录、切分 chunk、替换同名来源的旧版本、全库精确去重，并在所有嵌入成功后才原子更新 JSONL、Faiss 索引和审计记录。全量重建索引会产生嵌入模型调用费用；失败时正式知识库保持不变。

## 回归测评

评测集是 `legal_knowledge_base/evaluation_questions.jsonl`：13 个应回答问题和 4 个应拒答问题。金标以稳定章节关键词表示，不依赖重新切分后可能变化的 chunk ID。

```powershell
# 只校验评测集，不调用模型
python scripts/evaluate_legal_rag.py --dry-run

# 默认：评估召回、重排和前置 Verifier
python scripts/evaluate_legal_rag.py --mode retrieval

# 完整：额外评估回答引用和后置 Verifier
python scripts/evaluate_legal_rag.py --mode full
```

报告会写入 `legal_knowledge_base/evaluation_reports/`，仅记录题目、引用、命中章节和判断结果，不保存回答正文或 API Key。每次重新入库后，应先运行 retrieval 测评，再按需执行 full 测评。
