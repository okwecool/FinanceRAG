from __future__ import annotations


def normalize_text(text: str) -> str:
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def _find_boundary(text: str, target: int, window: int = 80) -> int:
    if target >= len(text):
        return len(text)

    start = max(0, target - window)
    end = min(len(text), target + window)
    boundary_chars = "。！？；\n"

    for idx in range(target, end):
        if text[idx] in boundary_chars:
            return idx + 1
    for idx in range(target, start, -1):
        if text[idx - 1] in boundary_chars:
            return idx
    return target


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    normalized = normalize_text(text)
    if not normalized:
        return []

    if len(normalized) <= chunk_size:
        return [normalized]

    chunks: list[str] = []
    step = max(1, chunk_size - overlap)
    start = 0

    while start < len(normalized):
        rough_end = min(len(normalized), start + chunk_size)
        end = _find_boundary(normalized, rough_end)
        if end <= start:
            end = rough_end

        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(normalized):
            break
        start += step

    return chunks
