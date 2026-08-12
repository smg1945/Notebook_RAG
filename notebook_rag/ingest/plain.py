from pathlib import Path

from notebook_rag.ingest.base import CorruptFile, ExtractedDoc


def extract_plain(path: Path) -> ExtractedDoc:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise CorruptFile(f"파일을 읽을 수 없습니다: {exc}") from exc
    return ExtractedDoc(text=text, page_starts=[0])
