# FinanceRAG Development Spec

## 1. 项目目标

FinanceRAG 是一个面向金融行业研报 PDF 的问答系统，当前重点支持以下能力：

- 面向多行业研报的本地建库与检索
- 结合 `FAISS + BM25 + hybrid` 的多路召回
- 基于本地 embedding / reranker 的证据排序
- 面向表格、图表和复杂 PDF 结构的增强问答
- 基于评测集与 badcase 的持续迭代优化

当前系统更偏向“可实验、可解释、可演示”的研究型工程实现，而不是完全面向生产部署的在线服务。

## 2. 代码结构

### 2.1 `src/config`

负责配置加载与环境变量管理。

- [`src/config/settings.py`](E:/Project/RAG_Project/FinanceRAG/src/config/settings.py)
  - 统一管理 API Key、模型名、索引目录、检索参数、query rewrite 开关等配置

### 2.2 `src/ingest`

负责 PDF 解析、切块与多模态证据抽取。

- [`src/ingest/pdf_loader.py`](E:/Project/RAG_Project/FinanceRAG/src/ingest/pdf_loader.py)
  - 负责逐页抽取文本、表格、图片等原始内容
- [`src/ingest/chunker.py`](E:/Project/RAG_Project/FinanceRAG/src/ingest/chunker.py)
  - 负责正文 chunk 切分
- [`src/ingest/table_extractor.py`](E:/Project/RAG_Project/FinanceRAG/src/ingest/table_extractor.py)
  - 负责表格级与行级 `table_row` 结构化表示
- [`src/ingest/figure_extractor.py`](E:/Project/RAG_Project/FinanceRAG/src/ingest/figure_extractor.py)
  - 负责图片区域提取、图题/图注构造与 `figure` 证据生成
- [`src/ingest/pipeline.py`](E:/Project/RAG_Project/FinanceRAG/src/ingest/pipeline.py)
  - 将正文、表格、图片统一整理成可入库的 `ChunkRecord`

### 2.3 `src/retrieve`

负责 embedding、向量检索、BM25 检索、query rewrite 和 reranker。

- [`src/retrieve/embedder.py`](E:/Project/RAG_Project/FinanceRAG/src/retrieve/embedder.py)
  - 本地 embedding 与 reranker 封装
- [`src/retrieve/index_store.py`](E:/Project/RAG_Project/FinanceRAG/src/retrieve/index_store.py)
  - 本地索引读写与 FAISS 搜索
- [`src/retrieve/bm25.py`](E:/Project/RAG_Project/FinanceRAG/src/retrieve/bm25.py)
  - 稀疏检索实现，优先使用 `sparse_text`
- [`src/retrieve/query_rewriter.py`](E:/Project/RAG_Project/FinanceRAG/src/retrieve/query_rewriter.py)
  - 语义 query rewrite 封装，当前通过大模型生成辅助检索 query，并配合相似度约束使用

### 2.4 `src/generate`

负责最终答案生成与上下文拼接。

- [`src/generate/qwen_client.py`](E:/Project/RAG_Project/FinanceRAG/src/generate/qwen_client.py)
  - 负责基于检索结果构造上下文、调用 Qwen 模型、输出最终答案
  - 当前已修复“同页 table_row 被错误去重”问题

### 2.5 `src/app`

负责 CLI、实验脚本与评测脚本。

- [`src/app/build_index.py`](E:/Project/RAG_Project/FinanceRAG/src/app/build_index.py)
  - 构建本地索引
- [`src/app/ask.py`](E:/Project/RAG_Project/FinanceRAG/src/app/ask.py)
  - 问答主入口，集成 category filter、hybrid 检索、rewrite、boost、rerank
- [`src/app/eval_recall.py`](E:/Project/RAG_Project/FinanceRAG/src/app/eval_recall.py)
  - 文档级 Recall 评测
- [`src/app/eval_multi_entity_table_qa.py`](E:/Project/RAG_Project/FinanceRAG/src/app/eval_multi_entity_table_qa.py)
  - 多实体表格问答专项评测
- [`src/app/experiment_*.py`](E:/Project/RAG_Project/FinanceRAG/src/app)
  - 参数实验脚本，包括 chunk、overlap、retrieval mode、hybrid alpha、query rewrite 等
- [`src/app/generate_eval_queries_*.py`](E:/Project/RAG_Project/FinanceRAG/src/app)
  - 自动生成评测集脚本
- [`src/app/summarize_multi_entity_badcases.py`](E:/Project/RAG_Project/FinanceRAG/src/app/summarize_multi_entity_badcases.py)
  - 汇总专项评测 badcase

## 3. 当前系统 skills / 能力描述

这里的 “skills” 指当前代码已经具备、并可继续迭代的工程能力。

### 3.1 PDF 解析与证据抽取

- 能处理多行业金融研报 PDF
- 支持正文 chunk 抽取
- 支持整表级 `table` 与行级 `table_row` 抽取
- 支持图片区域提取与 `figure` 证据生成
- 支持为表格和图片生成更适合检索的自然语言表示

### 3.2 检索与排序

- 支持本地 embedding 检索
- 支持 BM25 稀疏检索
- 支持 dense + sparse 的 `hybrid` 融合召回
- 支持 reranker 精排
- 支持 category filter、title boost、table boost、figure boost 等规则增强
- 支持多实体查询的覆盖式召回

### 3.3 Query Understanding

- 支持从 query 中提取：
  - category 候选
  - title 候选
  - entity 候选
- 支持基于语义模型的 query rewrite
- 支持 rewrite 的相似度门控
- 当前默认采用 `summary-only rewrite` 策略：
  - 仅在 summary / trend 类问题上启用 rewrite
  - 事实型和明确数值型问题默认保留原 query

### 3.4 生成与回答控制

- 支持基于检索证据的 grounded answer generation
- 支持引用来源输出
- 支持证据不足时的拒答
- 支持多实体表格问答场景下的结构化回答

### 3.5 评测与实验

- 支持文档级 Recall 评测
- 支持多实体表格问答专项评测
- 支持参数实验：
  - chunk size
  - chunk overlap
  - retrieval mode
  - hybrid alpha
  - rerank candidate k
  - query rewrite on/off
- 支持 badcase 汇总与问题定位

## 4. 当前默认策略

基于已有实验结果，当前推荐默认策略为：

- `chunk_size = 512`
- `chunk_overlap = 100`
- `retrieval_mode = hybrid`
- `hybrid_alpha = 0.5`
- `query_rewrite = summary-only`

工程上默认优先保证：

- 检索稳定性
- 证据可解释性
- 多实体表格问答的覆盖能力
- 改写链路失败时的安全回退

## 5. 后续迭代建议

### 5.1 检索层

- 继续优化 query rewrite 的触发策略
- 补充更细粒度的问题类型标签，例如 `compare`
- 进一步增强图表类 query 的专用路由

### 5.2 解析层

- 提升页眉 / 页脚 / 边角噪声清理能力
- 增强多栏版面解析
- 增强矢量图 / chart region 提取，而不只依赖 image block
- 逐步补充 OCR 与扫描件支持

### 5.3 生成层

- 强化多实体、多字段结构化抽取 prompt
- 为估值表、财务表补字段映射解释
- 将图表趋势问题与数值型问题使用不同回答模板

## 6. 开发约定

- 新功能优先通过实验脚本验证，不建议直接只看单条 case 判断效果。
- 新增检索逻辑时，应同时考虑：
  - 对 `fact` 的影响
  - 对 `summary` 的影响
  - 对表格问题的影响
- 若修改证据组织逻辑，应优先检查：
  - 同页多 chunk 是否被误去重
  - 表格行级证据是否被截断
  - figure / table 是否被正文噪声覆盖
- 若引入新模型能力，默认需要：
  - 有失败回退路径
  - 不影响主问答链路可用性
  - 能通过离线评测量化收益
