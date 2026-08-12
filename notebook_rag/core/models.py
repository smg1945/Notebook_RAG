"""도메인 데이터클래스. 외부 의존 없음."""

from dataclasses import dataclass
from enum import Enum


class SourceStatus(str, Enum):
    OK = "ok"
    FAILED = "failed"
    SKIPPED = "skipped"
    PENDING = "pending"


@dataclass(frozen=True)
class Chunk:
    """인덱싱 단위. 페이지 범위를 보유하는 것이 인용 기능의 토대다."""

    source_id: int
    ord: int
    text: str
    page_start: int
    page_end: int
    id: int | None = None

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("text가 비어 있습니다")
        if self.page_start < 1:
            raise ValueError(f"page_start는 1 이상이어야 합니다: {self.page_start}")
        if self.page_end < self.page_start:
            raise ValueError(
                f"page_end가 page_start보다 작습니다: {self.page_start} > {self.page_end}"
            )


_LABELS = (
    ("new", "신규"),
    ("updated", "갱신"),
    ("moved", "이동"),
    ("deleted", "삭제"),
    ("skipped", "건너뜀"),
    ("failed", "실패"),
)


@dataclass
class SyncReport:
    """인덱싱 결과 집계. 조용한 누락을 만들지 않기 위해 모든 결과를 센다."""

    new: int = 0
    updated: int = 0
    moved: int = 0
    deleted: int = 0
    skipped: int = 0
    failed: int = 0

    def summary_line(self) -> str:
        parts = [
            f"{label} {getattr(self, field)}"
            for field, label in _LABELS
            if getattr(self, field)
        ]
        return " · ".join(parts) if parts else "변경 없음"
