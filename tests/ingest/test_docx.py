import pytest

from notebook_rag.ingest import extract
from notebook_rag.ingest.base import CorruptFile


def test_docx_paragraphs_are_extracted(make_docx):
    path = make_docx("note.docx", paragraphs=["첫 문단", "둘째 문단"])

    doc = extract(path)

    assert "첫 문단" in doc.text
    assert "둘째 문단" in doc.text
    assert doc.page_starts == [0]


def test_docx_table_only_document_yields_its_cell_text(make_docx):
    """표만 있는 docx. paragraphs만 읽으면 빈 문자열이 되는 회귀 케이스."""
    path = make_docx(
        "table.docx",
        tables=[[["항목", "값"], ["출력", "3.5kW"]]],
    )

    doc = extract(path)

    assert doc.text.strip() != ""
    for cell in ("항목", "값", "출력", "3.5kW"):
        assert cell in doc.text


def test_docx_keeps_paragraph_and_table_text_in_document_order(make_docx):
    path = make_docx(
        "mixed.docx",
        paragraphs=["머리말 문단"],
        tables=[[["표안의칸"]]],
    )

    doc = extract(path)

    assert doc.text.index("머리말 문단") < doc.text.index("표안의칸")


def test_corrupt_docx_raises_corrupt_file(tmp_path):
    path = tmp_path / "broken.docx"
    path.write_bytes(b"PK\x03\x04 not really a docx")

    with pytest.raises(CorruptFile, match="docx"):
        extract(path)
