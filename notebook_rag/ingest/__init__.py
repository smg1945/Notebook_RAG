from pathlib import Path

from notebook_rag.ingest.base import (
    ExtractedDoc,
    ExtractionError,
    UnsupportedFormat,
)
from notebook_rag.ingest.docx import extract_docx
from notebook_rag.ingest.pdf import extract_pdf
from notebook_rag.ingest.plain import extract_plain

# .hwp는 파서가 없지만 의도적으로 포함한다. 스캔 대상에 들어와야
# status='failed'로 사용자에게 보이고, 조용히 누락되지 않는다.
DOCUMENT_EXTENSIONS = frozenset({".pdf", ".txt", ".md", ".docx", ".hwp"})

_ADAPTERS = {
    ".pdf": extract_pdf,
    ".txt": extract_plain,
    ".md": extract_plain,
    ".docx": extract_docx,
}

__all__ = [
    "DOCUMENT_EXTENSIONS",
    "ExtractedDoc",
    "ExtractionError",
    "extract",
]


def extract(path: Path) -> ExtractedDoc:
    adapter = _ADAPTERS.get(path.suffix.lower())
    if adapter is None:
        raise UnsupportedFormat(f"지원하지 않는 형식: {path.suffix}")
    return adapter(path)
