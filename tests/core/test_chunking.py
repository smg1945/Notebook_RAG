import pytest

from notebook_rag.core.chunking import chunk_document, page_for_offset


def test_page_for_offset_maps_boundaries():
    page_starts = [0, 100, 250]
    assert page_for_offset(0, page_starts) == 1
    assert page_for_offset(99, page_starts) == 1
    assert page_for_offset(100, page_starts) == 2
    assert page_for_offset(249, page_starts) == 2
    assert page_for_offset(250, page_starts) == 3


def test_page_for_offset_beyond_end_returns_last_page():
    assert page_for_offset(9999, [0, 100, 250]) == 3


def test_page_for_offset_single_page():
    assert page_for_offset(42, [0]) == 1


def test_chunk_spanning_page_boundary_records_both_pages():
    text = "a" * 300
    chunks = chunk_document(text, [0, 150], source_id=7, size=200, overlap=0)
    assert chunks[0].page_start == 1
    assert chunks[0].page_end == 2


def test_chunk_fully_inside_second_page():
    text = "a" * 300
    chunks = chunk_document(text, [0, 150], source_id=7, size=100, overlap=0)
    # chunks[1]은 [100,200)이라 경계를 넘어 (1,2)다. [200,300)인 chunks[2]가
    # 2페이지에 온전히 들어가는 첫 청크다.
    assert (chunks[1].page_start, chunks[1].page_end) == (1, 2)
    assert (chunks[2].page_start, chunks[2].page_end) == (2, 2)


def test_overlap_produces_expected_windows():
    text = "a" * 1000
    chunks = chunk_document(text, [0], source_id=1, size=800, overlap=120)
    assert len(chunks) == 2
    assert chunks[0].text == "a" * 800
    assert chunks[1].text == text[680:1000]
    assert [c.ord for c in chunks] == [0, 1]


def test_text_shorter_than_chunk_size_yields_one_chunk():
    chunks = chunk_document("hello", [0], source_id=1)
    assert len(chunks) == 1
    assert chunks[0].text == "hello"


def test_empty_text_yields_nothing():
    assert chunk_document("", [0], source_id=1) == []


def test_whitespace_only_text_yields_nothing():
    assert chunk_document("   \n\t ", [0], source_id=1) == []


def test_overlap_not_smaller_than_size_is_rejected():
    with pytest.raises(ValueError, match="overlap"):
        chunk_document("a" * 100, [0], source_id=1, size=100, overlap=100)


def test_empty_page_starts_is_rejected():
    with pytest.raises(ValueError, match="page_starts"):
        chunk_document("hello", [], source_id=1)
