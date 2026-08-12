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
def filler():
    """스캔본 판정(페이지당 100자)을 넘기기 위한 충분히 긴 본문."""
    return "\n".join(f"line {i} of body text here" for i in range(12))
