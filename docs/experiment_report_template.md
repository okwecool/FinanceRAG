# FinanceRAG 实验结果汇总

## 1. 实验目标

本实验主要验证金融研报 RAG 系统在不同检索配置下的文档级召回效果，并分析表格问答场景中的检索与证据组织问题。当前实验重点覆盖以下方向：

- `chunk_size` 对召回效果的影响
- `chunk_overlap` 对召回效果的影响
- `rerank_candidate_k` 对召回效果的影响
- `dense / bm25 / hybrid` 不同检索模式的效果差异
- `HYBRID_ALPHA` 融合权重对混合召回的影响
- `query rewrite` 对不同题型的影响
- 人工审校版表格测试集上的表格检索效果
- 典型 badcase 的定位与修复

当前评测指标以文档级 `Recall@K` 为主。对于每个测试问题，只要正确 PDF 出现在检索 TopK 的文档集合中，即记为命中。

## 2. 实验设置

### 2.1 数据与评测集

- 语料来源：金融研报 PDF，约 `200` 份
- 文档类别：`Software`、`Automobile`、`ELectronic`、`Semi-Conductor`
- 全量评测集：[eval_queries.jsonl](E:/Project/RAG_Project/FinanceRAG/eval/eval_queries.jsonl)
- 软件类专用评测集：[eval_queries_software.jsonl](E:/Project/RAG_Project/FinanceRAG/eval/eval_queries_software.jsonl)
- 人工审校版表格评测集：[eval_queries_table_curated.jsonl](E:/Project/RAG_Project/FinanceRAG/eval/eval_queries_table_curated.jsonl)
- 软件类评测样本数：`100`
- 人工审校版表格样本数：`28`
- 题型覆盖：`fact`、`summary`、`table_value`、`table_lookup`、`table_compare`

### 2.2 当前系统配置

- PDF 解析：`PyMuPDF`
- Embedding：本地模型 `bge-base-zh-v1.5`
- 向量索引：`FAISS`
- 稀疏检索：本地 `BM25`
- 检索模式：`hybrid`
- 精排模型：本地 `bge-reranker-v2-m3`
- 评测指标：`Recall@1 / Recall@3 / Recall@5 / Recall@10`

### 2.3 说明

- 当前实验主要评估检索阶段，不包含生成答案质量打分。
- `chunk_size` 与 `chunk_overlap` 实验基于原始召回链路完成。
- `rerank_candidate_k`、`retrieval_mode`、`HYBRID_ALPHA` 与 `query rewrite` 实验基于增强后的检索链路完成。
- 软件类实验使用 `Software-only` 测试集，并同时加了 `category=Software` 过滤。
- 表格实验以人工审校版测试集为正式结论依据，不再采用早期自动生成的表格测试集。

## 3. Chunk Size 实验

### 3.1 配置

- 固定 `chunk_overlap=100`
- 对比 `chunk_size=256 / 512 / 1024`

### 3.2 结果

| chunk_size | chunk_count | build_seconds | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 30954 | 246.54 | 0.4000 | 0.5400 | 0.5800 | 0.6000 |
| 512 | 11028 | 155.48 | 0.4500 | 0.5600 | 0.6200 | 0.6500 |
| 1024 | 6323 | 97.63 | 0.4200 | 0.5200 | 0.6400 | 0.6600 |

### 3.3 结论

- `256` 切块过碎，chunk 数显著膨胀，语义被打散，Recall 偏低。
- `512` 在 `Recall@1` 和 `Recall@3` 上最佳，综合效果最均衡。
- `1024` 在 `Recall@5` 和 `Recall@10` 略高，但前排命中能力不如 `512`。
- 当前默认建议：`chunk_size=512`。

## 4. Chunk Overlap 实验

### 4.1 配置

- 固定 `chunk_size=512`
- 对比 `chunk_overlap=0 / 100 / 200`

### 4.2 结果

| chunk_size | chunk_overlap | chunk_count | build_seconds | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 0 | 9735 | 127.80 | 0.4000 | 0.5200 | 0.5900 | 0.6400 |
| 512 | 100 | 10468 | 145.53 | 0.4600 | 0.5700 | 0.6200 | 0.6500 |
| 512 | 200 | 11786 | 168.42 | 0.4200 | 0.5700 | 0.6400 | 0.6600 |

### 4.3 结论

- `overlap=0` 效果最差，说明跨块边界信息丢失明显。
- `overlap=100` 在 `Recall@1` 上最好，综合最均衡。
- `overlap=200` 在 `Recall@5/10` 略高，但建库成本更高，前排精度反而下降。
- 当前默认建议：`chunk_overlap=100`。

## 5. Rerank Candidate K 实验

### 5.1 配置

- 固定最终返回 `final_top_k=5`
- 对比 `rerank_candidate_k=5 / 10 / 15 / 20 / 30`

### 5.2 结果

| rerank_candidate_k | final_top_k | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 | 5 | 0.5500 | 0.5700 | 0.5800 | 0.5800 |
| 10 | 5 | 0.5500 | 0.5700 | 0.5800 | 0.5800 |
| 15 | 5 | 0.5500 | 0.5700 | 0.5800 | 0.5800 |
| 20 | 5 | 0.5500 | 0.5700 | 0.5800 | 0.5800 |
| 30 | 5 | 0.5500 | 0.5700 | 0.5800 | 0.5800 |

### 5.3 按题型拆分

- `summary`：`Recall@1=0.48`，`Recall@5=0.52`
- `fact`：`Recall@1=0.76`，`Recall@5=0.76`

### 5.4 结论

- 扩大 `rerank_candidate_k` 对当前文档级 Recall 几乎没有帮助。
- 当前瓶颈不在 reranker 候选池大小，而在粗召回质量。
- `fact` 题显著强于 `summary` 题，后续优化应优先面向总结类问题的召回。

## 6. Software 子集的检索模式实验

### 6.1 配置

- 评测集：[eval_queries_software.jsonl](E:/Project/RAG_Project/FinanceRAG/eval/eval_queries_software.jsonl)
- 评测类别：`Software`
- 检索过滤：`category=Software`
- 对比 `dense / bm25 / hybrid`

### 6.2 结果

| retrieval_mode | sample_count | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| dense | 100 | 0.5300 | 0.6600 | 0.7300 | 0.7300 |
| bm25 | 100 | 0.4500 | 0.5600 | 0.5800 | 0.5800 |
| hybrid | 100 | 0.5700 | 0.7200 | 0.7500 | 0.7500 |

### 6.3 结论

- `bm25` 单独表现弱于 `dense`。
- `hybrid` 在所有指标上都优于 `dense`，说明关键词信号能补强向量召回盲区。
- 当前默认检索模式建议设为 `hybrid`。

## 7. HYBRID_ALPHA 实验

### 7.1 配置

- 固定 `retrieval_mode=hybrid`
- 对比 `HYBRID_ALPHA=0.3 / 0.5 / 0.7`
- 评测集：[eval_queries_software.jsonl](E:/Project/RAG_Project/FinanceRAG/eval/eval_queries_software.jsonl)

### 7.2 结果

| hybrid_alpha | sample_count | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.30 | 100 | 0.5100 | 0.6100 | 0.6300 | 0.6300 |
| 0.50 | 100 | 0.5700 | 0.7200 | 0.7500 | 0.7500 |
| 0.70 | 100 | 0.5200 | 0.7100 | 0.7800 | 0.7800 |

### 7.3 结论

- `0.5` 在 `Recall@1` 和 `Recall@3` 上表现最好，适合当前默认配置。
- `0.7` 在 `Recall@5` 和 `Recall@10` 上更高，说明更偏 dense 有利于深层召回。
- `0.3` 整体偏弱，不建议保留。
- 当前默认建议：`HYBRID_ALPHA=0.5`。

## 8. Query Rewrite 实验

### 8.1 配置

- 评测集：[eval_queries_software.jsonl](E:/Project/RAG_Project/FinanceRAG/eval/eval_queries_software.jsonl)
- 评测类别：`Software`
- 检索过滤：`category=Software`
- 改写模型：`qwen3.5-plus`
- 改写策略对比：
  - `off`：完全关闭 query rewrite
  - `on`：对所有问题启用语义 query rewrite
  - `summary-only`：仅对 summary / trend 类问题启用 query rewrite
- 安全约束：保留原始 query，并对辅助 query 做向量相似度过滤

### 8.2 结果

| rewrite | sample_count | rewrite_hit_rate | avg_rewrite_queries | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| off | 100 | 0.0000 | 0.00 | 0.7000 | 0.7900 | 0.8100 | 0.8100 |
| on | 100 | 0.2900 | 2.48 | 0.7100 | 0.8000 | 0.8200 | 0.8200 |
| summary-only | 100 | 0.2000 | 2.45 | 0.7100 | 0.8000 | 0.8200 | 0.8200 |

### 8.3 按题型拆分

- `summary`
  - `off`：`Recall@1=0.72`，`Recall@3=0.82`，`Recall@5=0.82`
  - `on`：`Recall@1=0.74`，`Recall@3=0.84`，`Recall@5=0.84`
  - `summary-only`：`Recall@1=0.74`，`Recall@3=0.84`，`Recall@5=0.84`
- `fact`
  - 三种策略结果一致：`Recall@1=0.68`，`Recall@3=0.76`，`Recall@5=0.80`

### 8.4 结论

- 语义 query rewrite 对整体 Recall 有小幅稳定提升。
- 增益几乎全部来自 `summary` 类问题，对 `fact` 类问题基本无帮助。
- `summary-only` 与全量 `on` 的 Recall 完全一致，但 rewrite 触发率更低（`0.20` vs `0.29`），说明更节省调用成本，也更稳。
- 当前最终策略不是“全量启用 rewrite”，而是“仅在 summary / trend 类问题上启用 rewrite”。
- 该模块的定位应是低侵入、小幅正收益的检索增强，而不是主召回能力来源。

## 9. 表格检索实验

### 9.1 早期自动生成表格测试集

早期自动生成的表格测试集包含文件名式问法、非自然查询和表头噪声，会显著低估系统真实能力，因此不作为正式结论依据。

### 9.2 人工审校版表格测试集

- 评测集：[eval_queries_table_curated.jsonl](E:/Project/RAG_Project/FinanceRAG/eval/eval_queries_table_curated.jsonl)
- 样本数：`28`
- 问题类型：`table_lookup`、`table_value`、`table_compare`
- 特点：去掉文件名式 query，改为接近真实用户的表格数值问法，并逐条人工审校。

### 9.3 结果

| retrieval_mode | sample_count | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| dense | 28 | 0.6429 | 0.8214 | 0.8571 | 0.8571 |
| bm25 | 28 | 0.5000 | 0.6786 | 0.6786 | 0.6786 |
| hybrid | 28 | 0.7143 | 0.8214 | 0.8214 | 0.8214 |

### 9.4 结论

- 人工审校后，表格检索效果明显优于早期自动测试集所反映的水平。
- `dense` 在 `Recall@5` 上最高，说明自然语言化后的表格行记录适合向量检索。
- `hybrid` 在 `Recall@1` 上最高，说明融合后的排序更容易把正确表格顶到最前面。
- 结论上应明确区分“测试集质量问题”和“系统真实能力问题”。

## 10. 表格结构化增强

### 10.1 增强内容

- 从整表级 `table` chunk 扩展到整表级 + 行级 `table_row`
- 行级记录继承表题、分组、企业名、时间列与指标语义
- 标准化时间字段，如 `25年E -> 2025E`
- 为表格构建双视图表示：
  - `text`：自然语言化描述，服务 dense 检索
  - `sparse_text`：结构化键值对，服务 BM25 检索

### 10.2 建库结果

一次完整建库后的统计如下：

```json
{
  "elapsed_seconds": 344.65,
  "content_type_counts": {
    "text": 10426,
    "table": 1167,
    "table_row": 5518
  },
  "backend": "faiss",
  "chunk_count": 17111,
  "dimension": 768
}
```

### 10.3 结论

- 当前系统已经具备“表级摘要 + 行级事实”的结构化表格检索能力。
- 对多实体数值问答，`table_row` 是关键提升点。

## 11. 最终推荐配置

基于目前实验结果，当前系统推荐默认配置如下：

```env
CHUNK_SIZE=512
CHUNK_OVERLAP=100
RETRIEVAL_MODE=hybrid
HYBRID_ALPHA=0.5
QUERY_REWRITE=summary-only
```

对于 query rewrite，当前默认推荐策略是仅在 summary / trend 类问题上启用；事实型和明确数值型问题保留原始 query。

如果以安全和稳定优先，调试时可优先关闭 reranker：

```bash
python -m src.app.ask --query "你的问题" --no-rerank
```

## 12. 代表性 Badcase 与修复

### 12.1 同页表格行证据被错误去重

问题场景：

- 查询：`比亚迪、吉利汽车和特斯拉中国的2025E交付量分别是多少？`
- 命中 PDF：[H3_AP202512141800241534_1.pdf](E:/Project/RAG_Project/FinanceRAG/pdfs/Automobile/H3_AP202512141800241534_1.pdf)
- 命中页码：第 `7` 页
- 目标表题：`图：国内主流车企电动车交付量（万辆）`

初始现象：

- 检索层已经召回了 3 条正确的 `table_row`：
  - 比亚迪：`2025E交付量=466`
  - 吉利汽车：`2025E交付量=176`
  - 特斯拉中国：`2025E交付量=81`
- 但生成模型最初只答出了其中 1 条，错误地声称其余企业缺乏证据。

根因分析：

- 问题不在检索，而在生成阶段证据编排。
- 旧版上下文构造按 `doc_id + page_num` 去重。
- 因为 3 条 `table_row` 都来自同一文档同一页，其余两条在进入模型前被错误删掉。

修复方案：

- 将去重粒度改为 `chunk_id`
- 对 `table` / `table_row` 允许同页多条证据共同进入上下文
- 保留对普通正文更保守的裁剪策略
- 强化提示词，要求对“分别是多少”类问题逐个核对实体

修复结果：

同一查询现在可正确输出：

- 比亚迪：`466` 万辆
- 吉利汽车：`176` 万辆
- 特斯拉中国：`81` 万辆

### 12.2 经验总结

- RAG 错答不一定来自检索失败，也可能来自证据组织策略。
- 在表格问答场景中，同页多行记录通常对应多个实体，不能简单按页级去重。
- 结构化证据的上下文构造应比普通正文更细粒度。

## 13. 面试表述模板

可以用下面这段话概括项目实验：

> 我做的是一个面向金融研报 PDF 的 RAG 系统，先完成了本地 embedding、FAISS 检索、BM25 稀疏检索、hybrid 融合和本地 reranker 的完整链路。实验上我主要比较了 chunk size、chunk overlap、rerank candidate 数量、dense/bm25/hybrid 检索模式、hybrid alpha 以及 query rewrite 等关键参数。结果上，`chunk_size=512`、`chunk_overlap=100` 是当前最均衡的切块配置，`hybrid` 检索优于单独 dense 和 BM25，`HYBRID_ALPHA=0.5` 在前排命中上表现最好。对于 query rewrite，我没有全量启用，而是通过实验发现它主要提升的是 summary 类问题，因此最终采用了 `summary-only` 策略，在保持与全量 rewrite 相同 Recall 提升的同时降低了调用成本。对于表格场景，我进一步把表格从整表级扩展到行级 `table_row`，并构建了人工审校版表格测试集。一个典型 badcase 是：检索已经召回了同页多个正确表格行，但生成阶段按页去重，导致同页其他证据被误删。修复为按 `chunk_id` 去重后，多实体表格问答恢复正常。这说明在 RAG 系统里，问题不只出在检索模型本身，证据编排策略同样是影响最终答案质量的关键环节。
