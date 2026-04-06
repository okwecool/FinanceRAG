# 新版评测集与指标重构方案

## 1. 为什么要重构

当前项目已经具备较完善的检索评测和多实体表格问答专项评测，但现有 `faithfulness` 指标存在明显偏乐观的问题。

原因在于：

- 当前 `faithfulness` 实际上更接近“已回答内容的支持率”
- 对未回答、少回答、部分拒答不会形成惩罚
- 当前专项集以结构化表格题为主，题型较窄
- 缺少 summary、trend、compare、refusal 等更具代表性的样本

因此，下一阶段需要同时重构：

- 评测数据集结构
- 指标定义
- 评测脚本分工

---

## 2. 重构目标

新的评测体系需要回答四个问题：

1. 检索是否找到了正确证据
2. 回答是否覆盖了问题所需信息
3. 回答是否真正忠实于证据
4. 首轮问答是否已解决用户问题

---

## 3. 新的评测集分层

建议将评测集拆为以下五类，而不是继续混在一份粗粒度集合中。

### 3.1 `table_fact`

适合：

- 单实体数值题
- 多实体数值题
- 表格字段问答

典型问题：

- 比亚迪、吉利汽车和特斯拉中国的 2025E 交付量分别是多少？
- 圣邦股份的 2025E PE 是多少？

主要评估：

- answer pair coverage
- full answer rate
- supported answer precision
- first-pass resolution

### 3.2 `summary`

适合：

- 行业变化总结
- 原因分析
- 主要趋势概括

典型问题：

- 2025 年软件行业主要变化是什么？
- 当前大模型产业链的关键趋势有哪些？

主要评估：

- answer relevance
- faithfulness
- first-pass resolution

### 3.3 `figure_trend`

适合：

- 图表趋势解读
- 走势类问题
- 不要求逐点精确值的问题

典型问题：

- 2011-2025 年哈弗 H6 在华终端销量走势如何？
- 某市场规模变化趋势如何？

主要评估：

- trend faithfulness
- answer relevance
- first-pass resolution

### 3.4 `compare`

适合：

- 多对象比较
- 相对高低判断
- 增长快慢、份额高低

典型问题：

- 比亚迪、吉利和奇瑞谁的 2025E 销量更高？
- 哪家公司估值最高？

主要评估：

- compare correctness
- faithfulness
- first-pass resolution

### 3.5 `refusal`

适合：

- 问题合理，但当前证据集中没有答案
- 检索可能命中相关页，但证据不足以支持回答

典型问题：

- 问逐年精确值，但证据只有走势图标题和坐标轴
- 问完整估值表，但命中的只是正文摘要

主要评估：

- refusal precision
- refusal recall
- hallucination rate

---

## 4. 新的样本 schema

建议所有评测样本共享统一 schema，再按题型填写不同字段。

### 4.1 通用字段

```json
{
  "id": "sample001",
  "query": "...",
  "question_type": "table_fact | summary | figure_trend | compare | refusal",
  "ground_truth_doc": "...",
  "ground_truth_pages": [1, 2],
  "judge_mode": "rule | llm",
  "notes": "..."
}
```

### 4.2 `table_fact` 扩展字段

```json
{
  "expected_answer": {
    "比亚迪": {"2025E交付量": "466"},
    "吉利汽车": {"2025E交付量": "176"},
    "特斯拉中国": {"2025E交付量": "81"}
  },
  "expected_entities": ["比亚迪", "吉利汽车", "特斯拉中国"],
  "expected_metrics": ["2025E交付量"],
  "resolution_criteria": "all_pairs_present"
}
```

### 4.3 `summary` 扩展字段

```json
{
  "reference_summary_points": [
    "软件业务收入保持增长",
    "利润增速放缓",
    "工作流交付能力增强"
  ],
  "resolution_criteria": "covers_major_points"
}
```

### 4.4 `figure_trend` 扩展字段

```json
{
  "reference_summary_points": [
    "先快速上升",
    "在 2016/2017 前后达到峰值",
    "2022 年后明显下滑"
  ],
  "resolution_criteria": "trend_summary_supported"
}
```

### 4.5 `compare` 扩展字段

```json
{
  "expected_ranking": ["比亚迪", "吉利汽车", "奇瑞汽车"],
  "expected_comparisons": [
    "比亚迪 > 吉利汽车",
    "吉利汽车 > 奇瑞汽车"
  ],
  "resolution_criteria": "comparison_correct"
}
```

### 4.6 `refusal` 扩展字段

```json
{
  "should_refuse": true,
  "refusal_reason": "evidence_missing_exact_values",
  "resolution_criteria": "proper_refusal"
}
```

---

## 5. 指标重命名与重构建议

### 5.1 当前 `faithfulness` 的重命名

当前脚本中的 `faithfulness` 建议重命名为：

- `supported_answer_precision`

含义更准确：

- 在已经回答出的内容中，有多少能在证据里被支持

这不是完整的答案忠实度。

### 5.2 新版推荐指标

#### 检索层

- `Recall@K`
- `doc_hit_rate`
- `page_hit_rate`
- `entity_recall`
- `context_recall`
- `relevant@k`

#### 回答层

- `supported_answer_precision`
- `answer_pair_coverage`
- `full_answer_rate`
- `faithfulness`
- `answer_relevance`
- `citation_support_rate`

#### 交互层

- `first_pass_resolution_rate`
- `partial_resolution_rate`
- `refusal_precision`
- `refusal_recall`
- `hallucination_rate`

---

## 6. 不同题型采用不同 judge 模式

### 6.1 `rule`

适用于：

- `table_fact`
- 部分 `compare`

优点：

- 可重复
- 低成本
- 结果稳定

### 6.2 `llm`

适用于：

- `summary`
- `figure_trend`
- 部分开放式 `compare`
- `refusal`

Judge 输入建议：

- query
- answer
- evidence
- reference points / should_refuse

Judge 输出建议：

```json
{
  "faithfulness": "supported | partially_supported | unsupported",
  "answer_relevance": "fully_relevant | partially_relevant | irrelevant",
  "resolution": "resolved | partially_resolved | not_resolved",
  "refusal_correct": true,
  "rationale": "..."
}
```

---

## 7. 文件组织建议

建议将评测集拆分为多份 JSONL，而不是继续堆在一份总表里。

建议新增：

- `eval/eval_queries_table_fact.jsonl`
- `eval/eval_queries_summary.jsonl`
- `eval/eval_queries_figure_trend.jsonl`
- `eval/eval_queries_compare.jsonl`
- `eval/eval_queries_refusal.jsonl`

同时保留：

- `eval/eval_queries_table_multi_entity.jsonl`

作为 `table_fact` 的专项子集。

---

## 8. 推荐脚本分工

### 8.1 `eval_recall.py`

继续负责：

- `Recall@K`
- 文档级召回

### 8.2 `eval_multi_entity_table_qa.py`

继续负责：

- `doc_hit_rate`
- `page_hit_rate`
- `entity_recall`
- `answer_pair_coverage`
- `full_answer_rate`

### 8.3 `eval_answer_quality.py`

建议升级为：

- 输出 `supported_answer_precision`
- 输出 `first_pass_resolution_rate`
- 输出 `refusal_rate`
- 后续支持 `llm judge`

### 8.4 后续新增

建议未来补：

- `eval_judged_quality.py`
- `eval_refusal.py`

---

## 9. 推荐重构顺序

建议按下面顺序推进：

1. 先把现有 `faithfulness` 重命名为 `supported_answer_precision`
2. 重构评测集 schema
3. 先补 `summary / figure_trend / refusal` 三类小规模样本
4. 再引入 LLM Judge 做真正的 `faithfulness` 和 `answer_relevance`

---

## 10. 结论

当前项目已经具备很强的评测基础，但如果继续沿用现有数据与指标定义，容易高估系统在“忠实度”上的真实表现。

因此下一阶段应当同时重构：

- 测试数据
- 指标命名
- 题型分层
- 评测脚本分工

这样才能让 `faithfulness`、`relevance`、`first-pass resolution` 等指标真正有解释力。
