"""텍스트를 페이지 범위가 붙은 청크로 자른다. 순수 함수만 있다."""

import bisect

from notebook_rag.core.models import Chunk


def page_for_offset(offset: int, page_starts: list[int]) -> int:
    """문자 오프셋이 속한 1-based 페이지 번호."""
    return bisect.bisect_right(page_starts, offset)


def chunk_document(
    text: str,
    page_starts: list[int],
    source_id: int,
    size: int = 800,
    overlap: int = 120,
) -> list[Chunk]:
    if not page_starts:
        raise ValueError("page_starts가 비어 있습니다")
    if overlap >= size:
        raise ValueError(f"overlap({overlap})은 size({size})보다 작아야 합니다")
    if not text.strip():
        return []

    step = size - overlap
    chunks: list[Chunk] = []
    start = 0
    ordinal = 0

    while start < len(text):
        end = min(start + size, len(text))
        piece = text[start:end]
        if piece.strip():
            chunks.append(
                Chunk(
                    source_id=source_id,
                    ord=ordinal,
                    text=piece,
                    page_start=page_for_offset(start, page_starts),
                    page_end=page_for_offset(end - 1, page_starts),
                )
            )
            ordinal += 1
        if end == len(text):
            break
        start += step

    return chunks
