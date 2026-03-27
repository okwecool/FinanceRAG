# FinanceRAG MVP

一个最小可运行的金融研报 RAG CLI 项目。

## 功能

- 从 `pdfs/` 递归扫描 PDF
- 使用 `PyMuPDF` 提取文本并切块
- 使用本地 embedding 构建本地向量索引
- 支持 `dense / bm25 / hybrid` 三种检索模式
- 支持按 `category` 过滤检索
- 支持本地 reranker 对候选结果精排
- 调用 Qwen 生成带引用的答案

## 安装

```bash
pip install -r requirements.txt
```

将 [`.env.example`](E:\Project\RAG_Project\FinanceRAG\.env.example) 复制为 `.env` 后填入 `DASHSCOPE_API_KEY`。

## 构建索引

```bash
python -m src.app.build_index
```

## 提问

```bash
python -m src.app.ask --query "2025年软件行业主要变化是什么？"
```

手动指定行业：

```bash
python -m src.app.ask --query "2025年软件行业主要变化是什么？" --category Software
```

## 说明

- 默认切块参数：`chunk_size=512`，`chunk_overlap=100`。
- 默认检索模式：`RETRIEVAL_MODE=hybrid`。
- `HYBRID_ALPHA` 用于控制 dense 与 BM25 融合权重，默认 `0.5`。
- 如需开启 reranker，需要在 `.env` 中设置：
  - `RERANK_ENABLED=true`
  - `RERANK_MODEL=你的本地reranker模型目录`
