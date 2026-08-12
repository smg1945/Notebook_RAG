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

    # 문서 전체 평균이 아니라 페이지별로 판정한다. 평균을 쓰면 앞부분만
    # 텍스트인 400쪽 스캔본이 통째로 버려지고, 그 반대도 조용히 통과한다.
    text_page_count = sum(
        1 for part in parts if len(part.strip()) >= MIN_CHARS_PER_PAGE
    )
    if text_page_count == 0:
        raise ScannedDocument(
            f"{len(page_starts)}페이지 모두 텍스트 레이어가 없습니다"
            " — 스캔본으로 판정했습니다"
        )

    return ExtractedDoc(
        text="".join(parts),
        page_starts=page_starts,
        page_count=len(page_starts),
        text_page_count=text_page_count,
    )
