from __future__ import annotations

from pathlib import Path


def _clean(text: str) -> str:
    return ' '.join(text.replace('\u3000', ' ').split())


def _looks_like_caption(text: str) -> bool:
    lowered = text.lower()
    return (
        text.startswith('图')
        or text.startswith('表')
        or text.startswith('figure')
        or text.startswith('chart')
        or '图：' in text
        or '图表' in text
        or 'figure' in lowered
    )


def _distance_y(rect_a, rect_b) -> float:
    if rect_a.y1 < rect_b.y0:
        return rect_b.y0 - rect_a.y1
    if rect_b.y1 < rect_a.y0:
        return rect_a.y0 - rect_b.y1
    return 0.0


def _extract_text_blocks(page, fitz) -> list[dict]:
    data = page.get_text('dict')
    blocks = []
    for block in data.get('blocks', []):
        if block.get('type') != 0:
            continue
        text_parts: list[str] = []
        for line in block.get('lines', []):
            for span in line.get('spans', []):
                text_parts.append(span.get('text', ''))
        text = _clean(' '.join(text_parts))
        if not text:
            continue
        blocks.append({'bbox': fitz.Rect(block.get('bbox')), 'text': text})
    return blocks


def _find_caption_for_rect(rect, text_blocks: list[dict]) -> tuple[str | None, str | None]:
    nearby: list[tuple[float, str]] = []
    caption: str | None = None
    caption_distance = 1e9

    for block in text_blocks:
        block_rect = block['bbox']
        horizontal_overlap = min(rect.x1, block_rect.x1) - max(rect.x0, block_rect.x0)
        if horizontal_overlap < min(rect.width, block_rect.width) * 0.2:
            continue
        dy = _distance_y(rect, block_rect)
        if dy > max(100, rect.height * 0.8):
            continue
        text = block['text']
        nearby.append((dy, text))
        if _looks_like_caption(text) and dy < caption_distance:
            caption = text
            caption_distance = dy

    nearby.sort(key=lambda item: item[0])
    context = ' '.join(text for _, text in nearby[:3]) if nearby else None
    return caption, context


def extract_figures_from_page(page, page_num: int, pdf_path: Path, output_root: Path) -> list[tuple[str, str, str | None, str]]:
    import fitz

    figures: list[tuple[str, str, str | None, str]] = []
    text_blocks = _extract_text_blocks(page, fitz)
    data = page.get_text('dict')

    image_index = 0
    for block in data.get('blocks', []):
        if block.get('type') != 1:
            continue
        bbox = block.get('bbox')
        if not bbox:
            continue
        rect = fitz.Rect(bbox)
        if rect.width < 80 or rect.height < 80:
            continue
        if rect.width * rect.height < 15000:
            continue

        image_index += 1
        caption, context = _find_caption_for_rect(rect, text_blocks)

        output_dir = output_root / pdf_path.stem
        output_dir.mkdir(parents=True, exist_ok=True)
        image_path = output_dir / f'p{page_num}_img{image_index}.png'

        try:
            pix = page.get_pixmap(clip=rect, matrix=fitz.Matrix(2, 2), alpha=False)
            pix.save(str(image_path))
        except Exception:
            continue

        title = caption or '图片区域'
        parts = [f'图片标题：{title}']
        if context and context != caption:
            parts.append(f'相关说明：{context}')
        parts.append(f'图片位置：第{page_num}页')
        parts.append(f'图片文件：{image_path.as_posix()}')
        dense_text = '\n'.join(parts)
        sparse_text = f'图片标题={title}；页码={page_num}；图片文件={image_path.as_posix()}'
        if context and context != caption:
            sparse_text += f'；相关说明={context}'
        figures.append((dense_text, sparse_text, caption, image_path.as_posix()))

    return figures
