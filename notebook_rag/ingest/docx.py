from pathlib import Path

import docx
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from notebook_rag.ingest.base import CorruptFile, ExtractedDoc


def _blocks(parent):
    """본문/셀 안의 문단과 표를 문서에 실린 순서대로 돌려준다.

    document.paragraphs만 읽으면 표 안의 텍스트가 통째로 빠진다.
    """
    element = getattr(parent, "_tc", None)  # 표 셀은 _tc, 문서 본문은 body
    if element is None:
        element = parent.element.body
    for child in element.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, parent)
        elif child.tag == qn("w:tbl"):
            yield Table(child, parent)


def _texts(parent) -> list[str]:
    parts: list[str] = []
    for block in _blocks(parent):
        if isinstance(block, Paragraph):
            parts.append(block.text)
        else:
            for row in block.rows:
                for cell in row.cells:
                    parts.extend(_texts(cell))
    return parts


def extract_docx(path: Path) -> ExtractedDoc:
    """docx에는 신뢰할 만한 페이지 경계가 없으므로 전체를 1페이지로 본다."""
    try:
        document = docx.Document(str(path))
        parts = _texts(document)
    except Exception as exc:
        raise CorruptFile(f"docx를 열 수 없습니다: {exc}") from exc
    return ExtractedDoc(text="\n".join(parts), page_starts=[0])
