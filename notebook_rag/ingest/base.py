"""추출 결과 타입과 예외 계층."""

from dataclasses import dataclass

MIN_CHARS_PER_PAGE = 100


@dataclass(frozen=True)
class ExtractedDoc:
    """text와, 각 페이지가 시작하는 문자 오프셋 목록.

    text_page_count < page_count면 일부 페이지만 텍스트가 나온 부분 추출이다.
    호출자가 이 사실을 사용자에게 알릴 수 있도록 결과에 담아 돌려준다.
    페이지 개념이 없는 형식(txt/docx)은 기본값 1/1로 전체 추출을 뜻한다.
    """

    text: str
    page_starts: list[int]
    page_count: int = 1
    text_page_count: int = 1

    @property
    def is_partial(self) -> bool:
        return self.text_page_count < self.page_count


class ExtractionError(Exception):
    """추출 실패의 최상위 예외. sync는 이것만 잡는다."""


class UnsupportedFormat(ExtractionError):
    """파서가 없는 형식. status='failed'로 기록된다."""


class ScannedDocument(ExtractionError):
    """텍스트 레이어가 없는 스캔본. status='skipped'로 기록된다."""


class CorruptFile(ExtractionError):
    """파일이 열리지 않거나 구조가 깨졌다. status='failed'로 기록된다."""
