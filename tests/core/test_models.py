import pytest

from notebook_rag.core.models import Chunk, SourceStatus, SyncReport


def test_chunk_rejects_reversed_page_range():
    with pytest.raises(ValueError, match="page_start"):
        Chunk(source_id=1, ord=0, text="hi", page_start=5, page_end=2)


def test_chunk_rejects_page_below_one():
    with pytest.raises(ValueError, match="page_start"):
        Chunk(source_id=1, ord=0, text="hi", page_start=0, page_end=1)


def test_chunk_rejects_blank_text():
    with pytest.raises(ValueError, match="text"):
        Chunk(source_id=1, ord=0, text="   ", page_start=1, page_end=1)


def test_chunk_accepts_single_page():
    chunk = Chunk(source_id=1, ord=0, text="hi", page_start=3, page_end=3)
    assert chunk.page_start == 3
    assert chunk.id is None


def test_source_status_values():
    assert SourceStatus.OK == "ok"
    assert SourceStatus.SKIPPED == "skipped"


def test_summary_line_omits_zero_counts():
    report = SyncReport(new=12, skipped=8, failed=2)
    assert report.summary_line() == "신규 12 · 건너뜀 8 · 실패 2"


def test_summary_line_when_nothing_changed():
    assert SyncReport().summary_line() == "변경 없음"


def test_summary_line_full():
    report = SyncReport(new=1, updated=2, moved=3, deleted=4, skipped=5, failed=6)
    assert report.summary_line() == (
        "신규 1 · 갱신 2 · 이동 3 · 삭제 4 · 건너뜀 5 · 실패 6"
    )
