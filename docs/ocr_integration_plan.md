# FinanceRAG OCR 接入方案

## 一、目标

为当前以可提取文本 PDF 为主的解析链路补充 OCR 能力，使系统能够处理以下场景：

- 扫描版 PDF
- 图片型页面
- 文字层缺失或质量很差的页面
- 图表或截图中包含的文字信息

OCR 接入的目标不是一次性覆盖所有复杂视觉场景，而是在当前架构基础上，先为低文本量页面提供稳定补偿能力，并尽量复用现有 chunk、检索和生成链路。

---

## 二、当前问题

当前系统的主要解析路径依赖：

- `PyMuPDF` 提取正文文本
- `find_tables()` 抽取表格
- image block / figure region 抽取图片

因此会出现以下问题：

- 对扫描件页面，正文几乎为空
- 图表页可能只有标题、刻度等碎片文字
- 图片中的关键说明无法进入索引
- 检索层命中了正确页，但证据不足以支持回答

---

## 三、总体设计

### 3.1 接入原则

OCR 接入应遵循以下原则：

- 优先作为补偿链路，而不是替代现有文本提取链路
- 只对高风险页面触发，避免无差别增加解析成本
- OCR 结果继续走当前 chunk / embedding / retrieval / generation 主流程
- OCR 结果需要带来源和置信度，便于调试与后续拒答控制

### 3.2 基本流程

建议的页面处理流程如下：

1. 先用 `PyMuPDF` 提取页面文本
2. 判断页面是否为“低文本量页面”
3. 若是，则渲染页面图片
4. 对页面图片执行 OCR
5. 将 OCR 结果转成文本块
6. 作为额外证据进入现有 pipeline

---

## 四、模块拆分

### 4.1 新增模块

建议新增：

- `src/ingest/ocr.py`

职责：

- 封装 OCR 客户端
- 提供页面 OCR 接口
- 返回统一结构的 OCR 结果

建议接口：

- `ocr_page(image_path) -> OcrPageResult`
- `ocr_image(image_bytes) -> OcrPageResult`

建议输出字段：

- `text`
- `lines`
- `blocks`
- `avg_confidence`
- `raw_result`

---

### 4.2 改造模块

#### `src/ingest/pdf_loader.py`

需要增加：

- 页面文本量检测
- 页面渲染为图片
- OCR 触发逻辑
- OCR 结果与正文结果合并

建议新增逻辑：

- 若页面提取文本长度 `< min_chars_for_text_page`
- 或者有效 token 太少
- 则触发 OCR

#### `src/ingest/pipeline.py`

需要增加：

- OCR 文本块的标准化处理
- OCR 结果转换为 `ChunkRecord`
- `content_type` / `extraction_method` 写入元数据

#### `src/models.py`

建议补充字段：

- `extraction_method: text | ocr | mixed`
- `ocr_confidence: float | None`

#### `src/app/build_index.py`

需要支持：

- 统计 OCR chunk 数量
- 在 manifest 或输出中打印 OCR 相关统计

---

## 五、OCR 触发策略

### 5.1 第一版建议

第一版建议采用保守启发式，不做复杂视觉分类。

触发条件可设为：

- 页面纯文本长度很短
- 页面中中文/英文字符数量不足
- 页面中抽出的 block 很少

例如：

- `len(page_text.strip()) < 80`
- 或去掉空格后有效字符数 `< 50`

### 5.2 例外情况

以下情况需要避免误触发：

- 纯图表页虽然正文少，但已经通过图题和 figure 路由抽到较强证据
- 页面主要是大表格，且表格抽取已成功

因此后续可以考虑更细策略：

- 若页面已成功抽到 `table` 或 `table_row` 很多，可降低 OCR 优先级
- 若页面已有高质量 figure 证据，也可避免重复 OCR

---

## 六、OCR 结果如何入库

### 6.1 推荐表示

第一版不建议把 OCR 结果做得太复杂，优先作为普通文本入库。

建议生成：

- `content_type = text`
- `extraction_method = ocr`

或更细一点：

- `content_type = ocr_text`

但考虑和现有检索兼容，第一版更推荐：

- `content_type = text`
- `source = ocr`

### 6.2 文本组织方式

建议先按“整页 OCR 文本”组织，不必一开始就做 OCR 行块级结构化。

例如：

```text
[OCR page 12]
图：2011-2025年哈弗H6在华终端销量走势（万辆）
2011 2012 2013 ... 2025E
0 10 20 30 40 50 60
2022年 H6崩盘关键点
比亚迪强势崛起
```

等第一版跑通后，再考虑：

- OCR line 级 chunk
- OCR block 级 chunk
- OCR 与 figure/table 联动

---

## 七、配置建议

建议在 `settings.py` 中新增：

- `OCR_ENABLED`
- `OCR_BACKEND`
- `OCR_MIN_TEXT_CHARS`
- `OCR_MAX_PAGES`（可选）
- `OCR_LANG`

建议默认值：

- `OCR_ENABLED=false`
- `OCR_MIN_TEXT_CHARS=80`
- `OCR_LANG=zh`

这样可以先保持默认行为不变，需要时再开启。

---

## 八、评测建议

OCR 接入后，建议至少做两类验证。

### 8.1 解析层验证

随机抽样若干低文本量页面，检查：

- OCR 是否被触发
- OCR 输出是否写入索引
- 索引统计中是否能看到 OCR 证据

### 8.2 问答层验证

建立一小组 OCR 专项问题，例如：

- 图表页中的标题问题
- 扫描件中的年份/数值问题
- 图片页中的趋势总结问题

比较：

- OCR 开 / 关
- Recall 是否提升
- 最终回答是否更完整

---

## 九、实现顺序建议

推荐按以下顺序开发：

1. `ocr.py` 封装 OCR 接口
2. `pdf_loader.py` 增加低文本页检测与 OCR 触发
3. `pipeline.py` 接入 OCR 结果入库
4. `build_index.py` 增加 OCR 统计
5. 抽样验证与小规模专项评测

---

## 十、阶段性验收标准

完成 OCR 第一版后，至少应满足：

- 可以对低文本量页面自动触发 OCR
- OCR 结果能进入 `chunks.jsonl`
- build_index 输出中可统计 OCR 证据数量
- 至少有 3 个案例能证明 OCR 带来了检索或回答增益

---

## 十一、当前判断

对于 FinanceRAG 来说，OCR 不是锦上添花，而是从“主要支持文本型 PDF”走向“支持更真实研报 PDF”的关键一步。

如果下一阶段只优先做一个方向，OCR 是最值得先落地的增强项之一。
