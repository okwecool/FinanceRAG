from __future__ import annotations

import argparse
import json
from pathlib import Path


def _resolve_latest(result_dir: Path) -> Path:
    candidates = sorted(result_dir.glob('multi_entity_table_eval_*.json'), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise RuntimeError(f'No multi-entity eval results found under: {result_dir}')
    return candidates[0]


def main() -> None:
    parser = argparse.ArgumentParser(description='Summarize badcases from multi-entity table QA evaluation results.')
    parser.add_argument('--result-file', default=None, help='Path to a multi_entity_table_eval_*.json result file. Defaults to the latest one.')
    parser.add_argument('--top', type=int, default=20, help='Maximum number of badcases to print.')
    args = parser.parse_args()

    project_root = Path.cwd()
    result_dir = project_root / 'eval' / 'results'
    result_file = Path(args.result_file) if args.result_file else _resolve_latest(result_dir)
    if not result_file.is_absolute():
        result_file = (project_root / result_file).resolve()

    payload = json.loads(result_file.read_text(encoding='utf-8'))
    details = payload.get('details', [])

    retrieval_gaps = []
    generation_gaps = []
    clean_success = 0

    for item in details:
        missing_entities = []
        missing_pairs = []
        for entity, info in item.get('entity_results', {}).items():
            if not info.get('retrieved'):
                missing_entities.append(entity)
            for field_label, hit in info.get('pair_hits', {}).items():
                if not hit:
                    missing_pairs.append(f'{entity}:{field_label}')

        if missing_entities:
            retrieval_gaps.append(
                {
                    'id': item['id'],
                    'query': item['query'],
                    'missing_entities': missing_entities,
                    'retrieved_pages': item.get('retrieved_pages', []),
                    'ground_truth_doc': item.get('ground_truth_doc'),
                }
            )
        elif missing_pairs:
            generation_gaps.append(
                {
                    'id': item['id'],
                    'query': item['query'],
                    'missing_pairs': missing_pairs,
                    'retrieved_pages': item.get('retrieved_pages', []),
                    'ground_truth_doc': item.get('ground_truth_doc'),
                    'answer_hint': item.get('answer_hint', ''),
                    'answer': item.get('answer', ''),
                }
            )
        else:
            clean_success += 1

    summary = {
        'result_file': str(result_file),
        'sample_count': len(details),
        'clean_success_count': clean_success,
        'retrieval_gap_count': len(retrieval_gaps),
        'generation_gap_count': len(generation_gaps),
    }

    print('=' * 72)
    print('Multi-Entity Badcase Summary')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('=' * 72)

    if retrieval_gaps:
        print('Retrieval Gaps')
        for item in retrieval_gaps[: args.top]:
            print(f"- {item['id']} | missing_entities={','.join(item['missing_entities'])}")
            print(f"  query: {item['query']}")
            print(f"  doc: {item['ground_truth_doc']} | retrieved_pages: {item['retrieved_pages']}")
        print('=' * 72)

    if generation_gaps:
        print('Generation Gaps')
        for item in generation_gaps[: args.top]:
            print(f"- {item['id']} | missing_pairs={','.join(item['missing_pairs'])}")
            print(f"  query: {item['query']}")
            print(f"  doc: {item['ground_truth_doc']} | retrieved_pages: {item['retrieved_pages']}")
            print(f"  expected: {item['answer_hint']}")
            print(f"  answer: {item['answer'][:240]}")
        print('=' * 72)


if __name__ == '__main__':
    main()
