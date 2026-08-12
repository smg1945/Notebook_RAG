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


def test_fully_text_pdf_reports_every_page_as_text(make_pdf, filler):
    path = make_pdf("full.pdf", [filler, filler])
    doc = extract(path)

    assert (doc.page_count, doc.text_page_count) == (2, 2)
    assert doc.is_partial is False


def test_mostly_scanned_pdf_still_yields_its_text_pages(make_pdf, filler):
    """평균으로 판정하면 통째로 버려지던 문서. 텍스트 페이지는 살려야 한다."""
    path = make_pdf("mostly_scan.pdf", [filler] + [""] * 9)
    doc = extract(path)

    assert (doc.page_count, doc.text_page_count) == (10, 1)
    assert doc.is_partial is True
    assert filler.splitlines()[0] in doc.text


def test_text_preface_does_not_rescue_a_scan_from_being_partial(make_pdf, filler):
    """앞부분만 텍스트인 문서가 '전체 정상'으로 보고되면 안 된다.

    페이지당 평균으로 보면 100자를 넘겨 조용히 통과하던 배치다.
    """
    path = make_pdf("preface.pdf", [filler, filler, "", ""])
    doc = extract(path)

    assert len(doc.text) / doc.page_count >= 100  # 평균 기준이라면 통과했을 문서
    assert doc.is_partial is True
    assert (doc.page_count, doc.text_page_count) == (4, 2)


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
