from pathlib import Path

import docx

from notebook_rag.ingest.base import CorruptFile, ExtractedDoc


def extract_docx(path: Path) -> ExtractedDoc:
    """docx에는 신뢰할 만한 페이지 경계가 없으므로 전체를 1페이지로 본다."""
    try:
        document = docx.Document(str(path))
    except Exception as exc:
        raise CorruptFile(f"docx를 열 수 없습니다: {exc}") from exc
    text = "\n".join(p.text for p in document.paragraphs)
    return ExtractedDoc(text=text, page_starts=[0])
