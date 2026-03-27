from __future__ import annotations

import argparse
import json
import re
from functools import lru_cache
from pathlib import Path

from src.app.generate_eval_queries_software import _extract_title

NOISY_TERMS = {
    '列1', '列2', '列3', '列4', '列5', '列6', '列7', '列8',
    '记录', '本行', '字段', '表格标题', 'markdown表',
}

VALUE_FOCUSED_TERMS = [
    'PE', 'EPS', '股价', '营收', '收入', '利润', '净利润', '同比', '环比', '销量',
    '份额', '市占率', '渗透率', '规模', '金额', '债券余额', '补贴', '出口'
]


def _clean(text: str) -> str:
    text = text.replace('\u3000', ' ')
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def _is_informative(term: str) -> bool:
    term = _clean(term).strip('：:|;；,.，。()（）[]【】')
    if not term or term in NOISY_TERMS:
        return False
    if len(term) < 2 or len(term) > 40:
        return False
    if re.fullmatch(r'[\d.%+:/\\\-]+', term):
        return False
    if term.startswith('列') and term[1:].isdigit():
        return False
    return True


def _parse_headers(sparse_text: str) -> list[str]:
    match = re.search(r'^字段：(.*)$', sparse_text, flags=re.MULTILINE)
    if not match:
        return []
    parts = [_clean(part) for part in match.group(1).split('|')]
    return [part for part in parts if _is_informative(part)]


def _parse_field_terms(sparse_text: str) -> list[str]:
    terms: list[str] = []
    for line in sparse_text.splitlines()[:10]:
        if not line.startswith('记录'):
            continue
        for value in re.findall(r'=([^；]+)', line):
            value = _clean(value)
            if _is_informative(value) and value not in terms:
                terms.append(value)
    return terms


def _parse_row_labels(sparse_text: str) -> list[str]:
    labels: list[str] = []
    for label in re.findall(r'记录\d+（([^）]+)）', sparse_text):
        label = _clean(label)
        if _is_informative(label) and label not in labels:
            labels.append(label)
    return labels


def _parse_table_title(text: str, fallback: str | None) -> str | None:
    match = re.search(r'^表格标题：(.*)$', text, flags=re.MULTILINE)
    title = _clean(match.group(1)) if match else _clean(fallback or '')
    if not title or title.startswith('表格（第'):
        return None
    if len(title) > 60:
        title = title[:60]
    return title


def _choose_focus_terms(field_terms: list[str], row_labels: list[str]) -> list[str]:
    merged: list[str] = []
    for term in field_terms + row_labels:
        if term not in merged:
            merged.append(term)
    return sorted(
        merged,
        key=lambda item: (0 if any(key.lower() in item.lower() for key in VALUE_FOCUSED_TERMS) else 1, len(item)),
    )[:6]


def _build_queries(report_title: str, table_topic: str | None, field_terms: list[str], row_labels: list[str]) -> list[tuple[str, str]]:
    focus_terms = _choose_focus_terms(field_terms, row_labels)
    field_pick = field_terms[:3] if field_terms else focus_terms[:3]
    row_pick = row_labels[:2] if row_labels else focus_terms[:2]

    subject = table_topic or '相关表格'
    field_phrase = '、'.join(field_pick) if field_pick else '关键指标'
    row_phrase = '、'.join(row_pick) if row_pick else '主要对象'

    return [
        ('table_lookup', f'《{report_title}》中关于{subject}的表格主要展示了哪些指标？'),
        ('table_value', f'根据《{report_title}》中的表格，{row_phrase}在{field_phrase}上的数据分别是多少？'),
        ('table_compare', f'《{report_title}》中的表格显示，{row_phrase}在{field_phrase}方面分别反映了什么变化？'),
    ]


@lru_cache(maxsize=512)
def _resolve_report_title(pdf_path: str) -> str:
    path = Path(pdf_path)
    try:
        title = _extract_title(path)
    except Exception:
        title = path.stem
    return _clean(title) or path.stem


def _quality_score(table: dict) -> tuple[int, int, int]:
    sparse_text = table.get('sparse_text') or table.get('text', '')
    headers = _parse_headers(sparse_text)
    field_terms = headers + [term for term in _parse_field_terms(sparse_text) if term not in headers]
    row_labels = _parse_row_labels(sparse_text)
    table_title = _parse_table_title(table.get('text', ''), table.get('table_title'))

    score = len(field_terms) * 2 + len(row_labels)
    if table_title:
        score += 3
    score += sum(1 for term in field_terms + row_labels if any(key.lower() in term.lower() for key in VALUE_FOCUSED_TERMS))
    return score, len(field_terms), len(row_labels)


def build_samples(index_path: Path, max_samples: int) -> list[dict]:
    table_chunks: list[dict] = []
    for line in index_path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if obj.get('content_type') == 'table':
            table_chunks.append(obj)

    ranked_tables = sorted(table_chunks, key=_quality_score, reverse=True)

    samples: list[dict] = []
    used_docs: set[str] = set()
    sample_id = 1

    for table in ranked_tables:
        doc_id = table['doc_id']
        if doc_id in used_docs:
            continue

        sparse_text = table.get('sparse_text') or table.get('text', '')
        headers = _parse_headers(sparse_text)
        field_terms = headers + [term for term in _parse_field_terms(sparse_text) if term not in headers]
        row_labels = _parse_row_labels(sparse_text)
        if len(field_terms) < 1 or len(row_labels) < 2:
            continue

        report_title = _resolve_report_title(table['file_path'])
        table_topic = _parse_table_title(table.get('text', ''), table.get('table_title'))
        queries = _build_queries(report_title, table_topic, field_terms, row_labels)

        for question_type, query in queries:
            samples.append(
                {
                    'id': f'tbq{sample_id:03d}',
                    'query': query,
                    'ground_truth_doc': doc_id,
                    'question_type': question_type,
                    'notes': f"page={table['page_num']} topic={table_topic or 'NA'} rows={','.join(row_labels[:3])} fields={','.join(field_terms[:3])}",
                }
            )
            sample_id += 1
            if len(samples) >= max_samples:
                return samples
        used_docs.add(doc_id)
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description='Generate a higher-quality table-focused eval set from indexed table chunks.')
    parser.add_argument('--index-file', default='artifacts/index/chunks.jsonl', help='Path to indexed chunk metadata.')
    parser.add_argument('--output', default='eval/eval_queries_table.jsonl', help='Output jsonl path.')
    parser.add_argument('--max-samples', type=int, default=120, help='Maximum number of eval samples to generate.')
    args = parser.parse_args()

    index_path = Path(args.index_file)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    samples = build_samples(index_path=index_path, max_samples=args.max_samples)
    with output_path.open('w', encoding='utf-8') as fh:
        for sample in samples:
            fh.write(json.dumps(sample, ensure_ascii=False) + '\n')

    print(json.dumps({
        'index_file': str(index_path.resolve()),
        'sample_count': len(samples),
        'output': str(output_path.resolve()),
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
