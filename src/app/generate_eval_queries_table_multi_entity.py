from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


Spec = dict[str, Any]


SPECS: list[Spec] = [
    {
        'id': 'metq001',
        'query': '《AI算力行业周报》的重点关注公司盈利预测表里，沃尔核材、通富微电和寒武纪-U的2025E PE分别是多少？',
        'doc_id': 'Software/H3_AP202603031820210524_1.pdf',
        'title_contains': '公司代码 名称 2026/2/27 EPS PE 投资评级',
        'entities': ['沃尔核材', '通富微电', '寒武纪-U'],
        'fields': [('PE_2', '2025E PE')],
        'question_type': 'table_multi_value',
    },
    {
        'id': 'metq002',
        'query': '根据《AI算力行业周报》的重点关注公司表，寒武纪-U和澜起科技的2026E EPS与2026E PE分别是多少？',
        'doc_id': 'Software/H3_AP202603031820210524_1.pdf',
        'title_contains': '公司代码 名称 2026/2/27 EPS PE 投资评级',
        'entities': ['寒武纪-U', '澜起科技'],
        'fields': [('EPS_3', '2026E EPS'), ('PE_3', '2026E PE')],
        'question_type': 'table_multi_value',
    },
    {
        'id': 'metq003',
        'query': '《AI算力行业周报》的重点关注公司表里，沃尔核材、澜起科技和通富微电的2025E EPS分别是多少？',
        'doc_id': 'Software/H3_AP202603031820210524_1.pdf',
        'title_contains': '公司代码 名称 2026/2/27 EPS PE 投资评级',
        'entities': ['沃尔核材', '澜起科技', '通富微电'],
        'fields': [('EPS_2', '2025E EPS')],
        'question_type': 'table_multi_value',
    },
    {
        'id': 'metq004',
        'query': '《迎Web4.0 看AI如何赋能应用》的投资评级表中，姚记科技、顺网科技和芒果超媒的2025E PE分别是多少？',
        'doc_id': 'Software/H3_AP202603051820306485_1.pdf',
        'title_contains': '公司代码 名称 2026-03-04 股价 EPS PE 投资评级',
        'entities': ['姚记科技', '顺网科技', '芒果超媒'],
        'fields': [('PE_2', '2025E PE')],
        'question_type': 'table_multi_value',
    },
    {
        'id': 'metq005',
        'query': '在《迎Web4.0 看AI如何赋能应用》的投资评级表中，恺英网络和完美世界的2025E、2026E PE分别是多少？',
        'doc_id': 'Software/H3_AP202603051820306485_1.pdf',
        'title_contains': '公司代码 名称 2026-03-04 股价 EPS PE 投资评级',
        'entities': ['恺英网络', '完美世界'],
        'fields': [('PE_2', '2025E PE'), ('PE_3', '2026E PE')],
        'question_type': 'table_multi_value',
    },
    {
        'id': 'metq006',
        'query': '《汽车零部件&机器人主线周报》的重点公司估值表里，福耀玻璃、拓普集团和均胜电子的2025E PE分别是多少？',
        'doc_id': 'Automobile/H3_AP202601111816923457_1.pdf',
        'title_contains': 'EPS（元/股）',
        'entities': ['福耀玻璃', '拓普集团', '均胜电子'],
        'fields': [('PE（倍）_2', '2025E PE')],
        'question_type': 'table_multi_value',
    },
    {
        'id': 'metq007',
        'query': '《汽车零部件&机器人主线周报》的估值表中，星宇股份和伯特利的2025E EPS与2025E PE分别是多少？',
        'doc_id': 'Automobile/H3_AP202601111816923457_1.pdf',
        'title_contains': 'EPS（元/股）',
        'entities': ['星宇股份', '伯特利'],
        'fields': [('EPS（元/股）_2', '2025E EPS'), ('PE（倍）_2', '2025E PE')],
        'question_type': 'table_multi_value',
    },
    {
        'id': 'metq008',
        'query': '《电动车2026年年度策略》的车企销量预测表中，比亚迪、吉利汽车和特斯拉中国的2025E交付量分别是多少？',
        'doc_id': 'Automobile/H3_AP202512141800241534_1.pdf',
        'title_contains': '图：国内主流车企电动车交付量（万辆）',
        'entities': ['比亚迪', '吉利汽车', '特斯拉中国'],
        'fields': [('2025E交付量', '2025E交付量')],
        'question_type': 'table_multi_value',
    },
    {
        'id': 'metq009',
        'query': '《电动车2026年年度策略》中，广汽埃安和小鹏汽车的2025E、2026E交付量及对应同比分别是多少？',
        'doc_id': 'Automobile/H3_AP202512141800241534_1.pdf',
        'title_contains': '图：国内主流车企电动车交付量（万辆）',
        'entities': ['广汽埃安', '小鹏汽车'],
        'fields': [('2025E交付量', '2025E交付量'), ('2025E交付量同比', '2025E交付量同比'), ('2026E交付量', '2026E交付量'), ('2026E交付量同比', '2026E交付量同比')],
        'question_type': 'table_multi_value',
    },
    {
        'id': 'metq010',
        'query': '《电动车2026年年度策略》的车企销量预测表中，比亚迪、长安汽车和小米汽车的2026E交付量分别是多少？',
        'doc_id': 'Automobile/H3_AP202512141800241534_1.pdf',
        'title_contains': '图：国内主流车企电动车交付量（万辆）',
        'entities': ['比亚迪', '长安汽车', '小米汽车'],
        'fields': [('2026E交付量', '2026E交付量')],
        'question_type': 'table_multi_value',
    },
    {
        'id': 'metq011',
        'query': '《行业研究·行业投资策略》的重点公司一览表中，圣邦股份、晶晨股份和澜起科技的2025E PE分别是多少？',
        'doc_id': 'Semi-Conductor/H3_AP202602111819868317_1.pdf',
        'title_contains': 'PE(TTM）',
        'entities': ['圣邦股份', '晶晨股份', '澜起科技'],
        'fields': [('表：重点公司一览表_9', '2025E PE')],
        'question_type': 'table_multi_value',
    },
    {
        'id': 'metq012',
        'query': '根据《行业研究·行业投资策略》的重点公司一览表，圣邦股份、翱捷科技-U和澜起科技的2026E PE分别是多少？',
        'doc_id': 'Semi-Conductor/H3_AP202602111819868317_1.pdf',
        'title_contains': 'PE(TTM）',
        'entities': ['圣邦股份', '翱捷科技-U', '澜起科技'],
        'fields': [('表：重点公司一览表_10', '2026E PE')],
        'question_type': 'table_multi_value',
    },
]


def _parse_kv(sparse_text: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for part in re.split(r'[；;]', sparse_text):
        part = part.strip()
        if not part or '=' not in part:
            continue
        key, value = part.split('=', 1)
        result[key.strip()] = value.strip()
    return result


def _load_rows(index_file: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in index_file.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if obj.get('content_type') != 'table_row':
            continue
        row = dict(obj)
        row['_kv'] = _parse_kv(obj.get('sparse_text', ''))
        rows.append(row)
    return rows


def _find_row(rows: list[dict[str, Any]], spec: Spec, entity: str) -> dict[str, Any]:
    candidates = []
    for row in rows:
        if row.get('doc_id') != spec['doc_id']:
            continue
        title = row.get('table_title') or row['_kv'].get('表格标题', '')
        if spec['title_contains'] not in title:
            continue
        if row['_kv'].get('企业') == entity:
            candidates.append(row)
    if not candidates:
        raise ValueError(f"未找到实体行: doc={spec['doc_id']} title~={spec['title_contains']} entity={entity}")
    candidates.sort(key=lambda item: item.get('page_num', 0))
    return candidates[0]


def _build_answer_hint(expected_values: dict[str, dict[str, str]]) -> str:
    parts: list[str] = []
    for entity, field_map in expected_values.items():
        details = '；'.join(f'{label}={value}' for label, value in field_map.items())
        parts.append(f'{entity}: {details}')
    return ' | '.join(parts)


def build_samples(index_file: Path) -> list[dict[str, Any]]:
    rows = _load_rows(index_file)
    samples: list[dict[str, Any]] = []
    for spec in SPECS:
        expected_values: dict[str, dict[str, str]] = {}
        pages: set[int] = set()
        table_title = None
        for entity in spec['entities']:
            row = _find_row(rows, spec, entity)
            pages.add(int(row['page_num']))
            table_title = row.get('table_title') or row['_kv'].get('表格标题')
            entity_values: dict[str, str] = {}
            for field_key, field_label in spec['fields']:
                if field_key not in row['_kv']:
                    raise ValueError(f"字段缺失: doc={spec['doc_id']} entity={entity} field={field_key}")
                entity_values[field_label] = row['_kv'][field_key]
            expected_values[entity] = entity_values
        samples.append(
            {
                'id': spec['id'],
                'query': spec['query'],
                'ground_truth_doc': spec['doc_id'],
                'question_type': spec['question_type'],
                'table_title': table_title,
                'ground_truth_pages': sorted(pages),
                'expected_values': expected_values,
                'answer_hint': _build_answer_hint(expected_values),
                'notes': f"multi_entity_table_eval; entities={','.join(spec['entities'])}; fields={','.join(label for _, label in spec['fields'])}; same_page_multi_row={'true' if len(pages)==1 else 'false'}",
            }
        )
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description='Generate a curated multi-entity table QA eval set.')
    parser.add_argument('--index-file', default='artifacts/index/chunks.jsonl')
    parser.add_argument('--output', default='eval/eval_queries_table_multi_entity.jsonl')
    args = parser.parse_args()

    index_file = Path(args.index_file)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    samples = build_samples(index_file)
    with output_path.open('w', encoding='utf-8') as fh:
        for sample in samples:
            fh.write(json.dumps(sample, ensure_ascii=False) + '\n')

    print(json.dumps({
        'sample_count': len(samples),
        'output': str(output_path.resolve()),
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
