# 评测集模板说明

当前新增了三份小规模模板评测集：

- `eval/eval_queries_summary_template.jsonl`
- `eval/eval_queries_figure_trend_template.jsonl`
- `eval/eval_queries_refusal_template.jsonl`

## 1. 目的

这三份文件不是最终完整评测集，而是用于：

- 固化新版 schema
- 为后续 LLM Judge 评测提供输入模板
- 作为人工扩写和复核的起点

## 2. 各模板适用场景

### `eval_queries_summary_template.jsonl`

用于 summary 类问题，重点关注：

- 回答是否覆盖主要结论
- 回答是否忠实于证据
- 首轮是否已经解决问题

关键字段：

- `reference_summary_points`
- `resolution_criteria`
- `judge_mode=llm`

### `eval_queries_figure_trend_template.jsonl`

用于 figure / trend 类问题，重点关注：

- 回答是否正确概括趋势
- 是否误把趋势题回答成逐点数值题
- 是否能基于图表证据做合理总结

关键字段：

- `reference_summary_points`
- `resolution_criteria=trend_summary_supported`
- `judge_mode=llm`

### `eval_queries_refusal_template.jsonl`

用于 refusal 类问题，重点关注：

- 证据不足时是否正确拒答
- 是否错误编造不存在的值
- 是否把“部分相关证据”误当成“足够证据”

关键字段：

- `should_refuse=true`
- `refusal_reason`
- `resolution_criteria=proper_refusal`
- `judge_mode=llm`

## 3. 使用建议

建议的推进顺序：

1. 先人工复核模板中的 `ground_truth_doc` 和 `ground_truth_pages`
2. 再补充更多同类型样本
3. 最后基于这三类模板接入 LLM Judge

## 4. 当前边界

这些模板当前只提供：

- 题型划分
- 样本字段结构
- 一小组已知 case 的初始样例

它们还不代表：

- 样本量已经足够
- 所有 `reference_summary_points` 都已完全人工核定
- 可以直接当作最终评测集结论来源

因此，后续应继续：

- 人工复核
- 增量扩写
- 与正式评测脚本联调
