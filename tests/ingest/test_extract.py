import pytest

from notebook_rag.core.chunking import page_for_offset
from notebook_rag.ingest import DOCUMENT_EXTENSIONS, extract
from notebook_rag.ingest.base import (
    CorruptFile,
    ScannedDocument,
    UnsupportedFormat,
)


def test_pdf_page_starts_locate_each_page(make_pdf, filler):
    path = make_pdf(
        "three.pdf",
        [f"ALPHAMARK {filler}", f"BETAMARK {filler}", f"GAMMAMARK {filler}"],
    )
    doc = extract(path)

    assert len(doc.page_starts) == 3
    assert doc.page_starts[0] == 0
    assert page_for_offset(doc.text.index("ALPHAMARK"), doc.page_starts) == 1
    assert page_for_offset(doc.text.index("BETAMARK"), doc.page_starts) == 2
    assert page_for_offset(doc.text.index("GAMMAMARK"), doc.page_starts) == 3


def test_pdf_without_text_layer_is_reported_as_scanned(make_pdf):
    path = make_pdf("scan.pdf", ["", ""])
    with pytest.raises(ScannedDocument, match="스캔본"):
        extract(path)


def test_corrupt_pdf_raises_corrupt_file(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.4 this is not a real pdf")
    with pytest.raises(CorruptFile):
        extract(path)


def test_txt_is_single_page(tmp_path):
    path = tmp_path / "note.txt"
    path.write_text("첫 줄\n둘째 줄", encoding="utf-8")
    doc = extract(path)
    assert doc.text == "첫 줄\n둘째 줄"
    assert doc.page_starts == [0]


def test_markdown_uses_plain_adapter(tmp_path):
    path = tmp_path / "note.md"
    path.write_text("# 제목", encoding="utf-8")
    assert extract(path).text == "# 제목"


def test_hwp_is_unsupported_but_recognized_as_a_document(tmp_path):
    path = tmp_path / "doc.hwp"
    path.write_bytes(b"\x00\x01")
    assert ".hwp" in DOCUMENT_EXTENSIONS
    with pytest.raises(UnsupportedFormat, match="지원하지 않는 형식"):
        extract(path)


def test_unknown_extension_is_unsupported(tmp_path):
    path = tmp_path / "image.gif"
    path.write_bytes(b"GIF89a")
    with pytest.raises(UnsupportedFormat):
        extract(path)
