from __future__ import annotations

import io
from dataclasses import dataclass

from PIL import Image


@dataclass(slots=True)
class OcrPageResult:
    text: str
    avg_confidence: float | None = None
    backend: str = 'none'


class BaseOcrEngine:
    backend_name = 'none'

    def ocr_image_bytes(self, image_bytes: bytes) -> OcrPageResult:
        raise NotImplementedError


class TesseractOcrEngine(BaseOcrEngine):
    backend_name = 'tesseract'

    def __init__(self, lang: str = 'chi_sim+eng', tesseract_cmd: str | None = None) -> None:
        try:
            import pytesseract
            from pytesseract import Output
        except ImportError as exc:
            raise RuntimeError(
                'OCR backend `tesseract` requires `pytesseract`. Run `pip install pytesseract` first.'
            ) from exc

        self._pytesseract = pytesseract
        self._output = Output
        self._lang = lang
        if tesseract_cmd:
            self._pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    def ocr_image_bytes(self, image_bytes: bytes) -> OcrPageResult:
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        data = self._pytesseract.image_to_data(
            image,
            lang=self._lang,
            output_type=self._output.DICT,
        )

        words: list[str] = []
        confidences: list[float] = []
        for text, conf in zip(data.get('text', []), data.get('conf', [])):
            cleaned = ' '.join(str(text).split())
            if not cleaned:
                continue
            words.append(cleaned)
            try:
                conf_value = float(conf)
            except (TypeError, ValueError):
                conf_value = -1.0
            if conf_value >= 0:
                confidences.append(conf_value)

        text = ' '.join(words).strip()
        avg_confidence = (sum(confidences) / len(confidences)) if confidences else None
        return OcrPageResult(text=text, avg_confidence=avg_confidence, backend=self.backend_name)


def create_ocr_engine(*, enabled: bool, backend: str, lang: str, tesseract_cmd: str | None = None) -> BaseOcrEngine | None:
    if not enabled:
        return None

    backend_name = backend.strip().lower()
    if backend_name == 'tesseract':
        return TesseractOcrEngine(lang=lang, tesseract_cmd=tesseract_cmd)

    raise RuntimeError(f'Unsupported OCR backend: {backend}')
