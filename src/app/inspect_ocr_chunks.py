from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description='Inspect OCR chunks from built index.')
    parser.add_argument('--index-dir', default='artifacts/index', help='Index directory containing chunks.jsonl')
    parser.add_argument('--sample-size', type=int, default=10, help='Number of OCR chunks to print')
    args = parser.parse_args()

    index_dir = Path(args.index_dir)
    metadata_path = index_dir / 'chunks.jsonl'
    if not metadata_path.exists():
        raise RuntimeError(f'Index metadata not found: {metadata_path}')

    ocr_records: list[dict] = []
    by_doc_counter: Counter[str] = Counter()
    by_page_counter: Counter[str] = Counter()
    samples_by_doc: dict[str, list[dict]] = defaultdict(list)

    for line in metadata_path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        data = json.loads(line)
        if data.get('extraction_method') != 'ocr':
            continue
        ocr_records.append(data)
        doc_id = data['doc_id']
        page_key = f"{doc_id}#p{data['page_num']}"
        by_doc_counter[doc_id] += 1
        by_page_counter[page_key] += 1
        if len(samples_by_doc[doc_id]) < 3:
            samples_by_doc[doc_id].append(data)

    summary = {
        'ocr_chunk_count': len(ocr_records),
        'ocr_doc_count': len(by_doc_counter),
        'ocr_page_count': len(by_page_counter),
        'top_docs': by_doc_counter.most_common(10),
        'top_pages': by_page_counter.most_common(10),
    }

    print('=' * 72)
    print('OCR Chunk Summary')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('=' * 72)
    print('Sample OCR Chunks')

    printed = 0
    for doc_id, records in samples_by_doc.items():
        for record in records:
            if printed >= args.sample_size:
                break
            snippet = ' '.join(record['text'].split())
            if len(snippet) > 280:
                snippet = snippet[:277] + '...'
            print(f"[{printed + 1}] doc={record['doc_id']} page={record['page_num']} conf={record.get('ocr_confidence')}")
            print(f"    snippet: {snippet}")
            printed += 1
        if printed >= args.sample_size:
            break
    print('=' * 72)


if __name__ == '__main__':
    main()
