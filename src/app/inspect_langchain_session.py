from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from src.app.session_state import clear_conversation_state, load_conversation_state
from src.config import load_settings


def _safe_session_id(session_id: str) -> str:
    return re.sub(r'[^0-9A-Za-z_.-]+', '_', session_id).strip('._') or 'default'


def _load_history(history_path: Path) -> list[dict]:
    if not history_path.exists():
        return []
    return json.loads(history_path.read_text(encoding='utf-8'))


def _format_history_item(item: dict) -> tuple[str, str]:
    message_type = str(item.get('type', 'unknown'))
    data = item.get('data', {}) or {}
    content = data.get('content', '')
    if isinstance(content, list):
        parts = []
        for piece in content:
            if isinstance(piece, dict):
                parts.append(str(piece.get('text', piece)))
            else:
                parts.append(str(piece))
        content = ' '.join(parts)
    return message_type, ' '.join(str(content).split())


def main() -> None:
    parser = argparse.ArgumentParser(description='Inspect LangChain chat history and structured session state.')
    parser.add_argument('--session-id', required=True, help='Session id to inspect.')
    parser.add_argument('--tail', type=int, default=10, help='How many recent history messages to show.')
    parser.add_argument('--clear-history', action='store_true', help='Clear only LangChain chat history for this session.')
    parser.add_argument('--clear-state', action='store_true', help='Clear only structured session state for this session.')
    args = parser.parse_args()

    settings = load_settings()
    safe_id = _safe_session_id(args.session_id)
    history_path = settings.session_dir / 'langchain_history' / f'{safe_id}.json'

    if args.clear_history and history_path.exists():
        history_path.unlink()
    if args.clear_state:
        clear_conversation_state(settings.session_dir, args.session_id)

    state = load_conversation_state(settings.session_dir, args.session_id)
    history_items = _load_history(history_path)
    tail = max(1, args.tail)
    recent_items = history_items[-tail:]

    print('=' * 72)
    print('Session Inspect')
    print(f'Session: {args.session_id}')
    print('=' * 72)
    print('Structured State')
    if state is None:
        print('None')
    else:
        print(json.dumps(state.to_dict(), ensure_ascii=False, indent=2))
    print('=' * 72)
    print(f'LangChain History: total={len(history_items)} file={history_path}')
    if not recent_items:
        print('None')
    else:
        for idx, item in enumerate(recent_items, start=max(1, len(history_items) - len(recent_items) + 1)):
            message_type, content = _format_history_item(item)
            print(f'[{idx}] {message_type}')
            print(f'    {content[:300]}{"..." if len(content) > 300 else ""}')
    print('=' * 72)


if __name__ == '__main__':
    main()
