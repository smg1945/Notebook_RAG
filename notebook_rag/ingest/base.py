"""추출 결과 타입과 예외 계층."""

from dataclasses import dataclass

MIN_CHARS_PER_PAGE = 100


@dataclass(frozen=True)
class ExtractedDoc:
    """text와, 각 페이지가 시작하는 문자 오프셋 목록."""

    text: str
    page_starts: list[int]


class ExtractionError(Exception):
    """추출 실패의 최상위 예외. sync는 이것만 잡는다."""


class UnsupportedFormat(ExtractionError):
    """파서가 없는 형식. status='failed'로 기록된다."""


class ScannedDocument(ExtractionError):
    """텍스트 레이어가 없는 스캔본. status='skipped'로 기록된다."""


class CorruptFile(ExtractionError):
    """파일이 열리지 않거나 구조가 깨졌다. status='failed'로 기록된다."""
