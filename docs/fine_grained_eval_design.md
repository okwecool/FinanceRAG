# 细粒度评测设计说明

## 1. 目标

在现有 `Recall@K`、多实体表格问答覆盖率等指标基础上，引入更细粒度的问答质量评测指标，用于回答以下问题：

- 检索到的证据是否真正覆盖回答所需上下文
- 最终答案是否忠实于证据
- 回答是否真正贴合问题
- 用户是否能在首轮问答中得到可接受结果

该设计以当前项目代码结构为基础，尽量复用：

- [`src/app/eval_recall.py`](E:/Project/RAG_Project/FinanceRAG/src/app/eval_recall.py)
- [`src/app/eval_multi_entity_table_qa.py`](E:/Project/RAG_Project/FinanceRAG/src/app/eval_multi_entity_table_qa.py)
- [`src/app/ask.py`](E:/Project/RAG_Project/FinanceRAG/src/app/ask.py)
- [`src/generate/qwen_client.py`](E:/Project/RAG_Project/FinanceRAG/src/generate/qwen_client.py)

---

## 2. 推荐评测分层

建议把评测拆成三层：

### 2.1 检索层

关注“证据是否找对”。

建议指标：

- `Recall@1 / Recall@3 / Recall@5 / Recall@10`
- `doc_hit_rate`
- `page_hit_rate`
- `entity_recall`
- `context_recall`
- `relevant@k`

### 2.2 回答层

关注“答案是否正确、忠实、相关”。

建议指标：

- `faithfulness`
- `answer_relevance`
- `citation_support_rate`
- `answer_pair_coverage`
- `full_answer_rate`

### 2.3 交互层

关注“用户首轮是否已解决问题”。

建议指标：

- `first_pass_resolution_rate`
- `partial_resolution_rate`
- `refusal_precision`
- `refusal_recall`

---

## 3. 当前项目最适合先落地的指标

考虑当前已有评测集与代码基础，建议优先落地以下 8 个指标：

- `Recall@5`
- `Context Recall`
- `Relevant@5`
- `Faithfulness`
- `Answer Relevance`
- `Answer Pair Coverage`
- `Full Answer Rate`
- `First Pass Resolution Rate`

其中：

- 表格 / 数值类问题优先用规则评测
- summary / figure trend 类问题优先用 LLM Judge 评测

---

## 4. 数据 schema 设计

### 4.1 推荐扩展字段

建议在现有评测样本中增加以下字段：

- `expected_answer`
- `expected_entities`
- `expected_metrics`
- `expected_pages`
- `reference_summary_points`
- `judge_mode`
- `resolution_criteria`

### 4.2 表格 / fact 类样本示例

```json
{
  "id": "metq001",
  "query": "比亚迪、吉利汽车和特斯拉中国的2025E交付量分别是多少？",
  "question_type": "table_multi_value",
  "ground_truth_doc": "Automobile/H3_AP202512141800241534_1.pdf",
  "ground_truth_pages": [7],
  "expected_answer": {
    "比亚迪": {"2025E交付量": "466"},
    "吉利汽车": {"2025E交付量": "176"},
    "特斯拉中国": {"2025E交付量": "81"}
  },
  "expected_entities": ["比亚迪", "吉利汽车", "特斯拉中国"],
  "expected_metrics": ["2025E交付量"],
  "judge_mode": "rule",
  "resolution_criteria": "all_pairs_present"
}
```

### 4.3 summary / trend 类样本示例

```json
{
  "id": "sumq001",
  "query": "2011-2025年哈弗H6在华终端销量走势如何？",
  "question_type": "figure_trend",
  "ground_truth_doc": "Automobile/H3_AP202512261808569758_1.pdf",
  "ground_truth_pages": [3, 4, 6, 8],
  "reference_summary_points": [
    "销量在2011-2016/2017年前后快速上升并达到峰值",
    "2022年是崩盘关键点",
    "2022年后持续下滑",
    "回答应以趋势总结为主，而非逐年精确数值"
  ],
  "judge_mode": "llm",
  "resolution_criteria": "trend_summary_supported"
}
```

---

## 5. 指标定义建议

### 5.1 Context Recall

定义：

- 检索结果是否覆盖了回答所需的关键证据点

适用：

- 多实体问题
- 多字段表格问题
- summary / trend 问题

规则版建议：

- 对 `expected_entities`、`expected_metrics`、`expected_pages` 做覆盖统计

### 5.2 Relevant@K

定义：

- Top-K 结果中有多少条与问题真实相关

实现建议：

- 对少量高质量评测集人工标记相关 chunk
- 或由 LLM Judge 判定每条 hit 是否 relevant

### 5.3 Faithfulness

定义：

- 回答中的结论是否被检索证据支持

实现建议：

#### 规则版

适用于：

- 数值题
- 表格题
- 多实体题

做法：

- 回答中的实体/数字/年份/指标必须能在 evidence 中找到对应支持

#### LLM Judge 版

适用于：

- summary
- figure trend
- 长文本解释题

Judge 输出：

- `supported`
- `partially_supported`
- `unsupported`

映射：

- `1.0 / 0.5 / 0.0`

### 5.4 Answer Relevance

定义：

- 最终回答是否真正回应了用户问题

Judge 输出建议：

- `fully_relevant`
- `partially_relevant`
- `irrelevant`

### 5.5 First Pass Resolution Rate

定义：

- 用户是否在首轮问答中已经得到可接受答案

判断依据建议：

#### 对 rule 样本

- 所有关键值都答全，记为 resolved
- 缺值或缺实体，记为 not resolved

#### 对 llm 样本

Judge 输出：

- `resolved`
- `partially_resolved`
- `not_resolved`

---

## 6. 建议新增脚本

### 6.1 `src/app/eval_answer_quality.py`

职责：

- 跑完整问答链路
- 评估：
  - `faithfulness`
  - `answer_relevance`
  - `first_pass_resolution_rate`
  - `citation_support_rate`

输入：

- 通用评测集 JSONL
- 问答结果
- 命中的证据 chunks

输出：

- `summary`
- `details`
- `by_question_type`

### 6.2 `src/app/eval_context_quality.py`

职责：

- 评估检索结果是否真正覆盖回答上下文
- 评估：
  - `context_recall`
  - `relevant@k`
  - `entity_coverage`

### 6.3 `src/app/judge_answer_quality.py`

职责：

- 封装 LLM Judge
- 输入：query / answer / evidence / reference points
- 输出结构化 JSON：

```json
{
  "faithfulness": "supported",
  "answer_relevance": "fully_relevant",
  "resolution": "resolved",
  "rationale": "..."
}
```

---

## 7. 建议的代码复用方式

### 7.1 复用现有问答链路

建议不要重复实现 retrieval / generation。

可直接复用：

- [`src/app/ask.py`](E:/Project/RAG_Project/FinanceRAG/src/app/ask.py) 的 `_retrieve_hits`
- [`src/retrieve`](E:/Project/RAG_Project/FinanceRAG/src/retrieve) 中的 embedder / reranker / bm25 / index
- [`src/generate/qwen_client.py`](E:/Project/RAG_Project/FinanceRAG/src/generate/qwen_client.py)

### 7.2 复用现有专项评测风格

建议沿用：

- `summary + details`
- `by_question_type`
- JSON 输出到 `eval/results`

风格上和：

- [`src/app/eval_recall.py`](E:/Project/RAG_Project/FinanceRAG/src/app/eval_recall.py)
- [`src/app/eval_multi_entity_table_qa.py`](E:/Project/RAG_Project/FinanceRAG/src/app/eval_multi_entity_table_qa.py)

保持一致。

---

## 8. 推荐落地顺序

建议按以下顺序推进：

1. 先扩展评测集 schema
2. 先实现 rule-based answer quality 评测
3. 再补 LLM Judge for summary / trend
4. 最后统一汇总成 answer quality dashboard

---

## 9. 当前最小可行版本（MVP）

如果只做第一版，建议先支持：

- `table_multi_value`：
  - `faithfulness`
  - `first_pass_resolution_rate`
  - `answer_pair_coverage`
- `summary / figure_trend`：
  - `faithfulness`
  - `answer_relevance`
  - `first_pass_resolution_rate`

这样投入最小，但已经足够支撑：

- 项目文档
- 实验汇报
- 面试解释

---

## 10. 总结

当前项目已经具备较强的检索评测基础，下一步不必再停留在单一 `Recall@K` 上，而应补充“回答是否忠实、是否相关、是否首轮解决”的指标体系。

这会让项目从“能检索”更进一步走向“能证明回答质量”。
