from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import fitz


NOISE_PATTERNS = [
    r"免责声明",
    r"请务必阅读",
    r"证券研究报告",
    r"内容目录",
    r"图表目录",
    r"版权声明",
    r"建议引用",
    r"工作论文",
    r"PAGE\s*\d+",
    r"SAC编号",
    r"投资评级",
    r"报告日期",
    r"分析师",
    r"资料来源",
    r"www\\.",
    r"https?://",
    r"版权所有",
    r"著作权",
    r"国际许可协议",
    r"本文件已授权",
    r"作者\s*/",
    r"发布授权",
]

GENERIC_TITLES = {
    "核心观点",
    "前言",
    "内容",
    "目录",
    "摘要",
    "简介",
    "结论",
    "投资要点",
    "行业研究",
    "行业专题",
}

QUESTION_TEMPLATES = [
    ("summary", "《{title}》这份报告主要讲了什么？"),
    ("fact", "根据《{title}》，报告的核心观点或主要结论是什么？"),
]


def _clean_text(text: str) -> str:
    text = text.replace("\u3000", " ")
    text = re.sub(r"\s+", " ", text).strip().strip("-—:：·•")
    return text


def _is_noise(line: str) -> bool:
    if not line:
        return True
    if line in GENERIC_TITLES:
        return True
    if len(line) < 4 or len(line) > 42:
        return True
    if re.fullmatch(r"[0-9A-Za-z .:/_%+\-]+", line):
        return True
    if re.fullmatch(r"[一二三四五六七八九十〇零○]+月.*", line):
        return True
    if re.fullmatch(r"\d{4}年\d{1,2}月\d{1,2}日", line):
        return True
    if re.fullmatch(r"\d+", line):
        return True
    if line.startswith(("图", "表", "资料来源", "附录", "请阅读")):
        return True
    if not re.search(r"[\u4e00-\u9fffA-Za-z]", line):
        return True
    for pattern in NOISE_PATTERNS:
        if re.search(pattern, line, flags=re.IGNORECASE):
            return True
    return False


def _normalize_title(line: str) -> str:
    line = line.strip('“”"')
    line = line.strip('《》')
    line = re.sub(r"^[A-Za-z][A-Za-z .,&-]{2,15}\s+", "", line)
    line = re.sub(r"\s+", " ", line).strip()
    return line


def _score_title(line: str, page_idx: int, line_idx: int) -> float:
    score = 0.0
    score += max(0, 30 - page_idx * 10 - line_idx)
    score += max(0, 20 - abs(len(line) - 14))
    if re.search(r"报告|周报|策略|蓝皮书|白皮书|专题|行业|月报|季报", line):
        score += 18
    if re.search(r"人工智能|AI|软件|互联网|算力|模型|应用|云|数据|Agent|智能", line, flags=re.IGNORECASE):
        score += 12
    if "研究" in line:
        score += 4
    return score


def _extract_title(pdf_path: Path) -> str:
    doc = fitz.open(pdf_path)
    candidates: list[tuple[float, str]] = []
    for page_idx in range(min(3, len(doc))):
        text = doc.load_page(page_idx).get_text("text")
        lines = [_clean_text(raw_line) for raw_line in text.splitlines()]
        for line_idx, line in enumerate(lines[:20]):
            if _is_noise(line):
                continue
            title = _normalize_title(line)
            if _is_noise(title):
                continue
            candidates.append((_score_title(title, page_idx, line_idx), title))
    if not candidates:
        return pdf_path.stem
    best = sorted(dict.fromkeys((title for _, title in candidates)), key=lambda title: max(score for score, text in candidates if text == title), reverse=True)[0]
    return best


def build_samples(pdf_root: Path) -> list[dict]:
    samples: list[dict] = []
    pdf_paths = sorted(pdf_root.glob("*.pdf"))
    sample_idx = 1
    for pdf_path in pdf_paths:
        title = _extract_title(pdf_path)
        rel_doc = f"Software/{pdf_path.name}"
        for question_type, template in QUESTION_TEMPLATES:
            samples.append(
                {
                    "id": f"swq{sample_idx:03d}",
                    "query": template.format(title=title),
                    "ground_truth_doc": rel_doc,
                    "question_type": question_type,
                    "notes": title,
                }
            )
            sample_idx += 1
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a clean Software-only eval set from pdfs/Software.")
    parser.add_argument("--pdf-dir", default="pdfs/Software", help="Directory containing software PDFs.")
    parser.add_argument("--output", default="eval/eval_queries_software.jsonl", help="Output jsonl path.")
    args = parser.parse_args()

    pdf_dir = Path(args.pdf_dir)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    samples = build_samples(pdf_dir)
    with output_path.open("w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    print(json.dumps({
        "pdf_count": len(list(pdf_dir.glob('*.pdf'))),
        "sample_count": len(samples),
        "output": str(output_path.resolve()),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
