from pathlib import Path

import pymupdf

from notebook_rag.ingest.base import (
    MIN_CHARS_PER_PAGE,
    CorruptFile,
    ExtractedDoc,
    ScannedDocument,
)


def extract_pdf(path: Path) -> ExtractedDoc:
    try:
        doc = pymupdf.open(path)
    except Exception as exc:
        raise CorruptFile(f"PDF를 열 수 없습니다: {exc}") from exc

    try:
        parts: list[str] = []
        page_starts: list[int] = []
        offset = 0
        for page in doc:
            page_starts.append(offset)
            page_text = page.get_text()
            parts.append(page_text)
            offset += len(page_text)
    except Exception as exc:
        raise CorruptFile(f"PDF 텍스트 추출 실패: {exc}") from exc
    finally:
        doc.close()

    if not page_starts:
        raise CorruptFile("페이지가 없습니다")

    text = "".join(parts)
    per_page = len(text) / len(page_starts)
    if per_page < MIN_CHARS_PER_PAGE:
        raise ScannedDocument(
            f"페이지당 평균 {per_page:.0f}자 — 스캔본으로 판정했습니다"
        )

    return ExtractedDoc(text=text, page_starts=page_starts)
