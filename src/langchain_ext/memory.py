from __future__ import annotations

import json
from pathlib import Path


def _ensure_langchain_core() -> None:
    try:
        import langchain_core  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            'Missing LangChain dependencies. Run `pip install langchain langchain-core langchain-openai` first.'
        ) from exc


class FileChatMessageHistoryFactory:
    @staticmethod
    def create(history_dir: Path, session_id: str):
        _ensure_langchain_core()
        from langchain_core.chat_history import BaseChatMessageHistory
        from langchain_core.messages import messages_from_dict, messages_to_dict

        class FileChatMessageHistory(BaseChatMessageHistory):
            def __init__(self, path: Path) -> None:
                self.path = path
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._messages = self._load_messages()

            @property
            def messages(self):
                return list(self._messages)

            def add_messages(self, messages) -> None:
                self._messages.extend(messages)
                payload = messages_to_dict(self._messages)
                self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')

            def clear(self) -> None:
                self._messages = []
                if self.path.exists():
                    self.path.unlink()

            def _load_messages(self):
                if not self.path.exists():
                    return []
                data = json.loads(self.path.read_text(encoding='utf-8'))
                return messages_from_dict(data)

        safe_id = ''.join(ch if ch.isalnum() or ch in '._-' else '_' for ch in session_id).strip('._') or 'default'
        return FileChatMessageHistory(history_dir / f'{safe_id}.json')
