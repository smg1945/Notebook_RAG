import docx
import pymupdf
import pytest


@pytest.fixture
def make_pdf(tmp_path):
    """페이지별 본문 문자열을 받아 실제 PDF 파일을 만든다.

    바이너리 픽스처를 저장소에 커밋하지 않기 위해 매번 생성한다.
    """

    def _make(name: str, pages: list[str]):
        doc = pymupdf.open()
        for body in pages:
            page = doc.new_page()
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 750), body, fontsize=11)
        path = tmp_path / name
        doc.save(path)
        doc.close()
        return path

    return _make


@pytest.fixture
def make_docx(tmp_path):
    """문단 목록과 표(행×열 문자열)를 받아 실제 .docx 파일을 만든다.

    PDF 픽스처와 같은 이유로 바이너리를 커밋하지 않고 매번 생성한다.
    """

    def _make(name: str, paragraphs=(), tables=()):
        document = docx.Document()
        for body in paragraphs:
            document.add_paragraph(body)
        for rows in tables:
            table = document.add_table(rows=len(rows), cols=len(rows[0]))
            for r, row in enumerate(rows):
                for c, cell_text in enumerate(row):
                    table.cell(r, c).text = cell_text
        path = tmp_path / name
        document.save(path)
        return path

    return _make


@pytest.fixture
def filler():
    """스캔본 판정(페이지당 100자)을 넘기기 위한 충분히 긴 본문."""
    return "\n".join(f"line {i} of body text here" for i in range(12))
