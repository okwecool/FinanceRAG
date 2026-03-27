from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

ZH_START = "\u4e00"
ZH_END = "\u9fff"

KW_TABLE = "\u8868"
KW_YOY = "\u540c\u6bd4"
KW_REVENUE = "\u6536\u5165"
KW_PROFIT = "\u5229\u6da6"
KW_SALES = "\u9500\u91cf"
KW_DELIVERY = "\u4ea4\u4ed8\u91cf"
KW_MARKET = "\u5e02\u573a"
KW_INDUSTRY = "\u884c\u4e1a"
KW_SHARE = "\u4efd\u989d"
KW_COMPANY = "\u4f01\u4e1a"
KW_GROUP = "\u5206\u7ec4"
KW_FIELD = "\u5b57\u6bb5"
KW_RECORD = "\u8bb0\u5f55"
KW_TITLE = "\u8868\u683c\u6807\u9898"
KW_MARKDOWN = "Markdown\u8868"
KW_ROW = "\u7b2c"
KW_ROW_SUFFIX = "\u884c"
KW_SHOWS = "\u663e\u793a"
KW_CONTAINS = "\u8be5\u8868\u5305\u542b\u5b57\u6bb5"
KW_IN_TABLE = "\u5728"
KW_IN_TABLE_SUFFIX = "\u8868\u4e2d"
KW_ENTITY = "\u4f01\u4e1a"
KW_KEY_DATA = "\u7684\u5173\u952e\u6570\u636e\u5305\u62ec"

TIME_ALIASES = {
    "25\u5e741-10\u6708": "2025\u5e741-10\u6708",
    "26\u5e741-10\u6708": "2026\u5e741-10\u6708",
    "25\u5e741-9\u6708": "2025\u5e741-9\u6708",
    "26\u5e741-9\u6708": "2026\u5e741-9\u6708",
    "25\u5e741-8\u6708": "2025\u5e741-8\u6708",
    "26\u5e741-8\u6708": "2026\u5e741-8\u6708",
    "25E": "2025E",
    "26E": "2026E",
    "27E": "2027E",
    "25A": "2025A",
    "26A": "2026A",
}


def _clean_cell(value: object) -> str:
    text = "" if value is None else str(value)
    text = text.replace("\u3000", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _row_to_cells(row: Iterable[object]) -> list[str]:
    return [_clean_cell(cell) for cell in row]


def _pad_rows(rows: list[list[str]]) -> list[list[str]]:
    width = max(len(row) for row in rows)
    return [row + [""] * (width - len(row)) for row in rows]


def _non_empty_ratio(values: list[str]) -> float:
    return sum(1 for value in values if value) / len(values) if values else 0.0


def _text_ratio(values: list[str]) -> float:
    merged = " ".join(values)
    if not merged:
        return 0.0
    text_chars = sum(1 for ch in merged if ch.isalpha() or ZH_START <= ch <= ZH_END)
    return text_chars / max(1, len(merged))


def _numeric_ratio(values: list[str]) -> float:
    candidates = [value for value in values if value]
    if not candidates:
        return 0.0
    numeric = sum(1 for value in candidates if re.search(r"\d", value))
    return numeric / len(candidates)


def _is_probable_header(row: list[str]) -> bool:
    if not any(row):
        return False
    return _non_empty_ratio(row) >= 0.3 and _text_ratio(row) >= 0.2 and _numeric_ratio(row) <= 0.85


def _is_probable_body(row: list[str]) -> bool:
    if not any(row):
        return False
    return _numeric_ratio(row) >= 0.35 or (_non_empty_ratio(row) >= 0.4 and _text_ratio(row) < 0.45)


def _fill_right(values: list[str]) -> list[str]:
    filled: list[str] = []
    last = ""
    for value in values:
        if value:
            last = value
            filled.append(value)
        else:
            filled.append(last)
    return filled


def _normalize_time_token(text: str) -> str:
    value = text.strip()
    if not value:
        return value
    for source, target in TIME_ALIASES.items():
        value = value.replace(source, target)
    value = re.sub(r"(?<!20)(25|26|27|28|29|30)\u5e74E", lambda m: f"20{m.group(1)}E", value)
    value = re.sub(r"(?<!20)(25|26|27|28|29|30)\u5e74A", lambda m: f"20{m.group(1)}A", value)
    return value


def _looks_like_time(value: str) -> bool:
    normalized = _normalize_time_token(value)
    return bool(re.search(r"20\d{2}(?:\u5e74(?:1-10\u6708|1-9\u6708|1-8\u6708|1-6\u6708|H1|Q[1-4]))?(?:E|A)?", normalized))


def _infer_title_metric(title: str) -> str | None:
    title_lower = title.lower()
    metric_map = [
        (KW_DELIVERY, [KW_DELIVERY, KW_SALES, "\u4ea7\u9500"]),
        (KW_REVENUE, [KW_REVENUE, "\u8425\u6536"]),
        (KW_PROFIT, [KW_PROFIT, "\u51c0\u5229\u6da6"]),
        (KW_SHARE, [KW_SHARE, "\u5e02\u5360\u7387"]),
        ("PE", ["pe", "\u5e02\u76c8\u7387"]),
        ("EPS", ["eps", "\u6bcf\u80a1\u6536\u76ca"]),
    ]
    for canonical, keywords in metric_map:
        if any(keyword in title_lower for keyword in keywords):
            return canonical
    return None




def _extract_page_level_title(page_text: str) -> str | None:
    if not page_text:
        return None
    figure_candidates: list[str] = []
    fallback_candidates: list[str] = []
    for raw_line in page_text.splitlines():
        line = _clean_cell(raw_line)
        if len(line) < 6:
            continue
        if re.match(r"^[??]\s*[?:]", line) or re.match(r"^[??]\d+\s*[?:]", line):
            figure_candidates.append(line)
            continue
        if line.startswith("?") or len(line) > 40:
            continue
        if any(keyword in line for keyword in [KW_DELIVERY, KW_SALES, KW_REVENUE, KW_PROFIT, 'PE', 'EPS', KW_TABLE]):
            fallback_candidates.append(line)
    if figure_candidates:
        return min(figure_candidates, key=len)[:120]
    if fallback_candidates:
        return min(fallback_candidates, key=len)[:120]
    return None

def _normalize_header_name(parts: list[str], metric_hint: str | None, previous_name: str | None) -> str:
    cleaned = [_normalize_time_token(part) for part in parts if part and part not in {"|", "-"}]
    if not cleaned:
        return previous_name or "col"

    last = cleaned[-1]
    prev = cleaned[-2] if len(cleaned) >= 2 else ""

    if last in {KW_YOY, "\u589e\u901f", "\u73af\u6bd4", "\u5360\u6bd4"}:
        base = prev or previous_name or metric_hint or "metric"
        if metric_hint and _looks_like_time(base) and not base.endswith(metric_hint):
            base = f"{base}{metric_hint}"
        return f"{base}{last}"

    if _looks_like_time(last) and metric_hint:
        return f"{last}{metric_hint}"

    if len(cleaned) == 1:
        return cleaned[0]

    return "".join(cleaned)


def _dedupe_headers(headers: list[str]) -> list[str]:
    counts: Counter[str] = Counter()
    deduped: list[str] = []
    for header in headers:
        counts[header] += 1
        if counts[header] == 1:
            deduped.append(header)
        else:
            deduped.append(f"{header}_{counts[header]}")
    return deduped


def _merge_header_rows(header_rows: list[list[str]], title: str) -> list[str]:
    width = max(len(row) for row in header_rows)
    propagated = [_fill_right(row + [""] * (width - len(row))) for row in header_rows]
    metric_hint = _infer_title_metric(title)

    merged: list[str] = []
    previous: str | None = None
    for col_idx in range(width):
        parts: list[str] = []
        seen: set[str] = set()
        for row in propagated:
            value = row[col_idx].strip()
            if not value or value in {"|", "-"}:
                continue
            if value in seen:
                continue
            seen.add(value)
            parts.append(value)
        header = _normalize_header_name(parts, metric_hint=metric_hint, previous_name=previous)
        previous = header
        merged.append(header or f"col{col_idx + 1}")
    return _dedupe_headers(merged)


def _choose_table_title(rows: list[list[str]], page_num: int, table_index: int, page_text: str = "") -> str:
    default = f"{KW_TABLE}\uff08\u7b2c{page_num}\u9875-\u8868{table_index}\uff09"
    page_title = _extract_page_level_title(page_text)
    if page_title:
        return page_title
    title_keywords = [KW_TABLE, KW_YOY, KW_REVENUE, KW_PROFIT, KW_SALES, KW_DELIVERY, "PE", "EPS", KW_MARKET, KW_INDUSTRY]
    for row in rows[:3]:
        merged = " ".join(cell for cell in row if cell).strip()
        if not merged:
            continue
        merged = merged[:80]
        if any(keyword.lower() in merged.lower() for keyword in title_keywords):
            return merged
    return default


def _select_header_rows(rows: list[list[str]]) -> tuple[list[list[str]], int]:
    header_rows: list[list[str]] = []
    body_start = 0
    for idx, row in enumerate(rows[:3]):
        if idx == 0 and _is_probable_header(row):
            header_rows.append(row)
            body_start = 1
            continue
        if header_rows and _is_probable_header(row) and not _is_probable_body(row):
            header_rows.append(row)
            body_start = idx + 1
            continue
        break
    if not header_rows:
        return [rows[0]], 1
    return header_rows, body_start


def _detect_entity_col(headers: list[str], body_rows: list[list[str]]) -> int:
    width = len(headers)
    best_idx = 0
    best_score = -1.0
    for col_idx in range(min(width, 4)):
        column = [row[col_idx] if col_idx < len(row) else "" for row in body_rows[:20]]
        non_empty = [value for value in column if value]
        if not non_empty:
            continue
        score = _text_ratio(non_empty) * 0.7 + _non_empty_ratio(column) * 0.3 - _numeric_ratio(non_empty) * 0.6
        if col_idx == 0:
            score += 0.05
        if col_idx == 1:
            score += 0.08
        if score > best_score:
            best_score = score
            best_idx = col_idx
    return best_idx


def _detect_group_cols(body_rows: list[list[str]], entity_col: int) -> list[int]:
    group_cols: list[int] = []
    for col_idx in range(entity_col):
        column = [row[col_idx] if col_idx < len(row) else "" for row in body_rows[:50]]
        non_empty = [value for value in column if value]
        if not non_empty:
            continue
        unique_count = len(set(non_empty))
        if unique_count <= 8 and _text_ratio(non_empty) >= 0.5:
            group_cols.append(col_idx)
    return group_cols


def _promote_entity_from_group_cols(body_rows: list[list[str]], group_cols: list[int], entity_col: int) -> list[list[str]]:
    if not group_cols:
        return body_rows
    rewritten: list[list[str]] = []
    for row in body_rows:
        copied = list(row)
        entity_value = copied[entity_col].strip() if entity_col < len(copied) else ""
        numeric_count = sum(1 for value in copied if value and re.search(r"\d", value))
        if not entity_value and numeric_count >= 2:
            candidate_cols = [col_idx for col_idx in group_cols if col_idx < len(copied) and copied[col_idx].strip()]
            if len(candidate_cols) == 1:
                promoted_col = candidate_cols[0]
                copied[entity_col] = copied[promoted_col].strip()
                copied[promoted_col] = ""
        rewritten.append(copied)
    return rewritten


def _forward_fill_groups(body_rows: list[list[str]], group_cols: list[int], entity_col: int) -> list[list[str]]:
    if not group_cols:
        return body_rows
    last_values = {col_idx: "" for col_idx in group_cols}
    filled_rows: list[list[str]] = []
    for row in body_rows:
        copied = list(row)
        entity_value = copied[entity_col].strip() if entity_col < len(copied) else ""
        for col_idx in group_cols:
            current = copied[col_idx].strip() if col_idx < len(copied) else ""
            if current:
                last_values[col_idx] = current
            elif entity_value and last_values[col_idx]:
                copied[col_idx] = last_values[col_idx]
        filled_rows.append(copied)
    return filled_rows


def _is_meaningful_row(row: list[str], entity_col: int) -> bool:
    entity = row[entity_col].strip() if entity_col < len(row) else ""
    non_empty = [value for value in row if value]
    if not entity or len(non_empty) < 2:
        return False
    return sum(1 for value in non_empty if re.search(r"\d", value)) >= 1


def _serialize_pairs(row: list[str], headers: list[str], skip_cols: set[int] | None = None) -> list[str]:
    skip_cols = skip_cols or set()
    pairs: list[str] = []
    for idx, value in enumerate(row):
        if idx in skip_cols or not value:
            continue
        header = headers[idx] if idx < len(headers) else f"col{idx + 1}"
        if value == header:
            continue
        pairs.append(f"{header}={value}")
    return pairs


def _to_markdown_table(headers: list[str], body_rows: list[list[str]], limit: int = 8) -> list[str]:
    clipped_headers = headers[: min(len(headers), 8)]
    if len(clipped_headers) < 2:
        return []
    lines = [
        f"{KW_MARKDOWN}:",
        "| " + " | ".join(clipped_headers) + " |",
        "| " + " | ".join(["---"] * len(clipped_headers)) + " |",
    ]
    for row in body_rows[:limit]:
        clipped_row = (row + [""] * len(clipped_headers))[: len(clipped_headers)]
        lines.append("| " + " | ".join(clipped_row) + " |")
    return lines


def _build_table_dense_view(title: str, headers: list[str], body_rows: list[list[str]]) -> str:
    focus_headers = [header for header in headers if header][:6]
    lines = [f"{KW_TITLE}\uff1a{title}"]
    if focus_headers:
        lines.append(f"{KW_CONTAINS}\uff1a" + "\u3001".join(focus_headers))
    for row_index, row in enumerate(body_rows[:10], start=1):
        preview = "\uff1b".join(_serialize_pairs(row, headers)[:6])
        if preview:
            lines.append(f"{KW_ROW}{row_index}{KW_ROW_SUFFIX}{KW_SHOWS}\uff1a{preview}")
    lines.extend(_to_markdown_table(headers, body_rows))
    return "\n".join(lines)


def _build_table_sparse_view(title: str, headers: list[str], body_rows: list[list[str]]) -> str:
    lines = [f"{KW_TITLE}\uff1a{title}", f"{KW_FIELD}\uff1a{' | '.join(headers)}"]
    for row_index, row in enumerate(body_rows, start=1):
        pairs = _serialize_pairs(row, headers)
        if pairs:
            lines.append(f"{KW_RECORD}{row_index}\uff1a" + "\uff1b".join(pairs))
    return "\n".join(lines)


def _build_row_dense_view(title: str, group_labels: list[str], entity: str, pairs: list[str]) -> str:
    group_prefix = ""
    if group_labels:
        group_prefix = f"{KW_GROUP}\u4e3a\u201c{' / '.join(group_labels)}\u201d\uff0c"
    return f"{KW_IN_TABLE}\u201c{title}\u201d{KW_IN_TABLE_SUFFIX}\uff0c{group_prefix}{KW_COMPANY}\u201c{entity}\u201d{KW_KEY_DATA}\uff1a" + "\uff1b".join(pairs) + "\u3002"


def _expand_metric_alias_pairs(pairs: list[str]) -> list[str]:
    expanded = list(pairs)
    for pair in pairs:
        if '=' not in pair:
            continue
        header, value = pair.split('=', 1)
        if '交付量' in header:
            expanded.append(header.replace('交付量', '销量') + '=' + value)
    return expanded


def _build_row_sparse_view(title: str, group_labels: list[str], entity: str, pairs: list[str]) -> str:
    lines = [f"{KW_TITLE}={title}"]
    if group_labels:
        lines.append(f"{KW_GROUP}=" + " / ".join(group_labels))
    lines.append(f"{KW_COMPANY}={entity}")
    lines.extend(_expand_metric_alias_pairs(pairs))
    return "\uff1b".join(lines)


def format_table_chunks(rows: list[list[object]], page_num: int, table_index: int, page_text: str = "") -> list[tuple[str, str, str | None, str]]:
    normalized_rows = []
    for row in rows:
        cells = _row_to_cells(row)
        if any(cells):
            normalized_rows.append(cells)

    if len(normalized_rows) < 2:
        return []

    padded_rows = _pad_rows(normalized_rows)
    if len(padded_rows[0]) < 2:
        return []

    title = _choose_table_title(padded_rows, page_num=page_num, table_index=table_index, page_text=page_text)
    header_rows, body_start = _select_header_rows(padded_rows)
    headers = _merge_header_rows(header_rows, title=title)
    body_rows = [row for row in padded_rows[body_start:] if any(row)]
    if not body_rows:
        return []

    entity_col = _detect_entity_col(headers, body_rows)
    group_cols = _detect_group_cols(body_rows, entity_col)
    body_rows = _promote_entity_from_group_cols(body_rows, group_cols, entity_col)
    body_rows = _forward_fill_groups(body_rows, group_cols, entity_col)

    chunks: list[tuple[str, str, str | None, str]] = []
    chunks.append((
        _build_table_dense_view(title, headers, body_rows),
        _build_table_sparse_view(title, headers, body_rows),
        title,
        "table",
    ))

    skip_cols = set(group_cols + [entity_col])
    for row in body_rows:
        if not _is_meaningful_row(row, entity_col):
            continue
        entity = row[entity_col].strip()
        group_labels = [row[col_idx].strip() for col_idx in group_cols if row[col_idx].strip()]
        pairs = _serialize_pairs(row, headers, skip_cols=skip_cols)
        if not pairs:
            continue
        chunks.append((
            _build_row_dense_view(title, group_labels, entity, pairs),
            _build_row_sparse_view(title, group_labels, entity, pairs),
            title,
            "table_row",
        ))

    return chunks
