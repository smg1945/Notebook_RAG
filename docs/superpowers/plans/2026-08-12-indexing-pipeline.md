# 인덱싱 파이프라인 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 폴더를 등록하면 그 안의 문서를 추출·청킹·임베딩해 SQLite/FTS5/Chroma 3개 저장소에 인덱싱하고, 이후 변경분만 재인덱싱하는 파이프라인을 만든다.

**Architecture:** 의존 방향은 단방향이다 — `core`(순수 함수) ← `ingest`/`indexing` ← `cli`. 정확도를 좌우하는 로직(청킹 경계, 변경 감지 diff)은 전부 `core`와 `indexing.manifest`의 순수 함수로 분리해 파일시스템·모델 없이 검증한다. 인덱싱은 소스 단위 멱등 갱신(기존 청크 삭제 → 삽입 → 매니페스트 커밋 순)으로 3개 저장소 정합성을 확보한다.

**Tech Stack:** Python 3.11+, PyMuPDF(fitz), python-docx, chromadb, SQLite FTS5(표준 라이브러리), pytest. 임베딩 모델(sentence-transformers/BGE-m3)은 선택적 의존성이며 테스트는 `FakeEmbedder`로 돈다.

## Global Constraints

- 스펙 원본: `docs/superpowers/specs/2026-08-12-notebook-rag-design.md`
- Python 3.11 이상. 표준 라이브러리 `sqlite3`가 FTS5를 지원해야 한다.
- 패키지 루트는 `notebook_rag/`, 테스트는 `tests/`. `src/` 레이아웃은 쓰지 않는다.
- **의존 방향 단방향**: `core`는 어떤 내부 모듈도 import하지 않는다. `ingest`/`indexing`은 `core`만 import한다. 역방향 import 금지.
- **전체 테스트 스위트는 네트워크·API 키·모델 다운로드 없이 통과해야 한다.** 실모델이 필요한 테스트는 `@pytest.mark.eval` 마커로 기본 실행에서 제외한다.
- 청킹 기본값: 크기 800자, 겹침 120자.
- 스캔본 판정: **페이지당 평균 추출 문자 100자 미만**.
- 문서 확장자 화이트리스트: `.pdf .txt .md .docx .hwp`. `.hwp`는 지원하지 않지만 **의도적으로 포함**해서 `status='failed'`로 사용자에게 보이게 한다. 이미지·압축 파일은 스캔 대상에서 제외한다.
- `Source.status` 값은 `ok` / `failed` / `skipped` / `pending` 넷뿐이다.
- 커밋 메시지는 한국어 Conventional Commits (`feat(core): ...`). 각 태스크 끝에서 커밋한다.

## 이 계획에서 의도적으로 다루지 않는 것

스펙의 인덱싱 절에 있는 **문서별 요약 생성**(`Source.summary`)은 계획 3으로 미룬다. `llm.Provider`가 있어야 하는데 그건 계획 3의 산출물이고, 지금 넣으면 "모델 없이 도는 테스트" 제약이 깨진다. `sources.summary` 컬럼은 이번에 만들어두되 계획 3까지 `NULL`로 남는다.

계획 3에서 이 요약을 채울 때는 `sync`의 소스 단위 루프에 후처리 훅을 추가하는 형태가 된다 — 스키마 변경은 필요 없다.

---

## File Structure

| 파일 | 책임 |
|---|---|
| `pyproject.toml` | 패키지 메타데이터, 의존성, pytest 설정 |
| `notebook_rag/core/models.py` | `Chunk` `SourceStatus` `SyncReport` 데이터클래스. 검증 규칙 보유 |
| `notebook_rag/core/chunking.py` | `page_for_offset`, `chunk_document`. 순수 함수 |
| `notebook_rag/ingest/base.py` | `ExtractedDoc`와 예외 계층 |
| `notebook_rag/ingest/pdf.py` | PyMuPDF 추출 + `page_starts` + 스캔본 판정 |
| `notebook_rag/ingest/plain.py` | txt/md 추출 |
| `notebook_rag/ingest/docx.py` | docx 추출 |
| `notebook_rag/ingest/__init__.py` | 확장자 → 어댑터 디스패치 |
| `notebook_rag/storage/schema.py` | DDL. FTS5 외부 콘텐츠 테이블 + 동기화 트리거 |
| `notebook_rag/storage/db.py` | 커넥션 헬퍼, FTS5 가용성 확인 |
| `notebook_rag/indexing/embedder.py` | `Embedder` 프로토콜, `FakeEmbedder`, `Bge3Embedder` |
| `notebook_rag/indexing/vectors.py` | Chroma 래퍼 (`add` / `delete_by_source` / `query`) |
| `notebook_rag/indexing/manifest.py` | `diff_by_stat`, `detect_moves`. 순수 함수 |
| `notebook_rag/indexing/scanner.py` | 폴더 순회 → `FileStat[]`, 파일 해싱 |
| `notebook_rag/indexing/sync.py` | 오케스트레이션. 멱등 갱신 + 실패 격리 |
| `notebook_rag/cli.py` | `notebook create/list`, `index` 명령 |
| `tests/conftest.py` | 임시 DB, PDF 생성 픽스처 |

---

### Task 1: 프로젝트 스캐폴딩과 core.models

**Files:**
- Create: `pyproject.toml`
- Create: `notebook_rag/__init__.py`, `notebook_rag/core/__init__.py`
- Create: `notebook_rag/core/models.py`
- Test: `tests/core/test_models.py`

**Interfaces:**
- Consumes: 없음 (첫 태스크)
- Produces:
  - `SourceStatus` — `str` Enum: `OK="ok"`, `FAILED="failed"`, `SKIPPED="skipped"`, `PENDING="pending"`
  - `Chunk(source_id: int, ord: int, text: str, page_start: int, page_end: int, id: int | None = None)` — frozen dataclass, 생성 시 검증
  - `SyncReport` — 가변 dataclass, 필드 `new/updated/moved/deleted/skipped/failed: int = 0`, 메서드 `summary_line() -> str`

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/core/test_models.py`:

```python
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
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `pytest tests/core/test_models.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'notebook_rag'`

- [ ] **Step 3: pyproject.toml 작성**

```toml
[project]
name = "notebook-rag"
version = "0.1.0"
description = "노트북 단위 로컬 자료 RAG"
requires-python = ">=3.11"
dependencies = [
    "pymupdf>=1.24",
    "python-docx>=1.1",
    "chromadb>=0.5",
]

[project.optional-dependencies]
embeddings = ["sentence-transformers>=3.0"]
dev = ["pytest>=8.0"]

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
include = ["notebook_rag*"]

[tool.pytest.ini_options]
testpaths = ["tests"]
markers = [
    "eval: 실제 임베딩 모델이 필요한 검색 품질 테스트 (기본 실행에서 제외)",
]
addopts = "-m 'not eval'"
```

- [ ] **Step 4: 최소 구현 작성**

`notebook_rag/__init__.py`와 `notebook_rag/core/__init__.py`는 빈 파일로 생성한다.

`notebook_rag/core/models.py`:

```python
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
```

- [ ] **Step 5: 테스트 통과 확인**

Run: `pip install -e ".[dev]" && pytest tests/core/test_models.py -v`
Expected: 7 passed

- [ ] **Step 6: 커밋**

```bash
git add pyproject.toml notebook_rag/ tests/
git commit -m "feat(core): 도메인 모델과 프로젝트 스캐폴딩"
```

---

### Task 2: core.chunking — 페이지 범위 계산

**Files:**
- Create: `notebook_rag/core/chunking.py`
- Test: `tests/core/test_chunking.py`

**Interfaces:**
- Consumes: `Chunk` (Task 1)
- Produces:
  - `page_for_offset(offset: int, page_starts: list[int]) -> int` — 1-based 페이지 번호
  - `chunk_document(text: str, page_starts: list[int], source_id: int, size: int = 800, overlap: int = 120) -> list[Chunk]`
  - `page_starts` 규약: `page_starts[i]`는 (i+1)번째 페이지가 시작하는 문자 오프셋. `page_starts[0] == 0`. 빈 리스트는 허용하지 않는다.

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/core/test_chunking.py`:

```python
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
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `pytest tests/core/test_chunking.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'notebook_rag.core.chunking'`

- [ ] **Step 3: 최소 구현 작성**

`notebook_rag/core/chunking.py`:

```python
"""텍스트를 페이지 범위가 붙은 청크로 자른다. 순수 함수만 있다."""

import bisect

from notebook_rag.core.models import Chunk


def page_for_offset(offset: int, page_starts: list[int]) -> int:
    """문자 오프셋이 속한 1-based 페이지 번호."""
    return bisect.bisect_right(page_starts, offset)


def chunk_document(
    text: str,
    page_starts: list[int],
    source_id: int,
    size: int = 800,
    overlap: int = 120,
) -> list[Chunk]:
    if not page_starts:
        raise ValueError("page_starts가 비어 있습니다")
    if overlap >= size:
        raise ValueError(f"overlap({overlap})은 size({size})보다 작아야 합니다")
    if not text.strip():
        return []

    step = size - overlap
    chunks: list[Chunk] = []
    start = 0
    ordinal = 0

    while start < len(text):
        end = min(start + size, len(text))
        piece = text[start:end]
        if piece.strip():
            chunks.append(
                Chunk(
                    source_id=source_id,
                    ord=ordinal,
                    text=piece,
                    page_start=page_for_offset(start, page_starts),
                    page_end=page_for_offset(end - 1, page_starts),
                )
            )
            ordinal += 1
        if end == len(text):
            break
        start += step

    return chunks
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `pytest tests/core/test_chunking.py -v`
Expected: 11 passed

- [ ] **Step 5: 커밋**

```bash
git add notebook_rag/core/chunking.py tests/core/test_chunking.py
git commit -m "feat(core): 페이지 범위를 보존하는 청킹"
```

---

### Task 3: ingest — 포맷 어댑터와 page_map

**Files:**
- Create: `notebook_rag/ingest/base.py`, `pdf.py`, `plain.py`, `docx.py`, `__init__.py`
- Create: `tests/conftest.py`
- Test: `tests/ingest/test_extract.py`

**Interfaces:**
- Consumes: 없음 (`core`에 의존하지 않는다)
- Produces:
  - `ExtractedDoc(text: str, page_starts: list[int])` — frozen dataclass
  - `extract(path: pathlib.Path) -> ExtractedDoc` — 확장자로 어댑터 디스패치
  - 예외: `ExtractionError` ← `UnsupportedFormat` / `ScannedDocument` / `CorruptFile`
  - 상수 `DOCUMENT_EXTENSIONS: frozenset[str]` = `{".pdf", ".txt", ".md", ".docx", ".hwp"}`
  - 상수 `MIN_CHARS_PER_PAGE: int` = `100`

- [ ] **Step 1: 픽스처와 실패하는 테스트 작성**

`tests/conftest.py`:

```python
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
```

`tests/ingest/test_extract.py`:

```python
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
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `pytest tests/ingest -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'notebook_rag.ingest'`

- [ ] **Step 3: base.py 구현**

`notebook_rag/ingest/base.py`:

```python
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
```

- [ ] **Step 4: 어댑터 3종 구현**

`notebook_rag/ingest/pdf.py`:

```python
from pathlib import Path

import pymupdf

from notebook_rag.ingest.base import (
    MIN_CHARS_PER_PAGE,
    CorruptFile,
    ExtractedDoc,
    ScannedDocument,
)


def extract_pdf(path: Path) -> ExtractedDoc:
    try:
        doc = pymupdf.open(path)
    except Exception as exc:
        raise CorruptFile(f"PDF를 열 수 없습니다: {exc}") from exc

    try:
        parts: list[str] = []
        page_starts: list[int] = []
        offset = 0
        for page in doc:
            page_starts.append(offset)
            page_text = page.get_text()
            parts.append(page_text)
            offset += len(page_text)
    except Exception as exc:
        raise CorruptFile(f"PDF 텍스트 추출 실패: {exc}") from exc
    finally:
        doc.close()

    if not page_starts:
        raise CorruptFile("페이지가 없습니다")

    text = "".join(parts)
    per_page = len(text) / len(page_starts)
    if per_page < MIN_CHARS_PER_PAGE:
        raise ScannedDocument(
            f"페이지당 평균 {per_page:.0f}자 — 스캔본으로 판정했습니다"
        )

    return ExtractedDoc(text=text, page_starts=page_starts)
```

`notebook_rag/ingest/plain.py`:

```python
from pathlib import Path

from notebook_rag.ingest.base import CorruptFile, ExtractedDoc


def extract_plain(path: Path) -> ExtractedDoc:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise CorruptFile(f"파일을 읽을 수 없습니다: {exc}") from exc
    return ExtractedDoc(text=text, page_starts=[0])
```

`notebook_rag/ingest/docx.py`:

```python
from pathlib import Path

import docx

from notebook_rag.ingest.base import CorruptFile, ExtractedDoc


def extract_docx(path: Path) -> ExtractedDoc:
    """docx에는 신뢰할 만한 페이지 경계가 없으므로 전체를 1페이지로 본다."""
    try:
        document = docx.Document(str(path))
    except Exception as exc:
        raise CorruptFile(f"docx를 열 수 없습니다: {exc}") from exc
    text = "\n".join(p.text for p in document.paragraphs)
    return ExtractedDoc(text=text, page_starts=[0])
```

- [ ] **Step 5: 디스패처 구현**

`notebook_rag/ingest/__init__.py`:

```python
from pathlib import Path

from notebook_rag.ingest.base import (
    ExtractedDoc,
    ExtractionError,
    UnsupportedFormat,
)
from notebook_rag.ingest.docx import extract_docx
from notebook_rag.ingest.pdf import extract_pdf
from notebook_rag.ingest.plain import extract_plain

# .hwp는 파서가 없지만 의도적으로 포함한다. 스캔 대상에 들어와야
# status='failed'로 사용자에게 보이고, 조용히 누락되지 않는다.
DOCUMENT_EXTENSIONS = frozenset({".pdf", ".txt", ".md", ".docx", ".hwp"})

_ADAPTERS = {
    ".pdf": extract_pdf,
    ".txt": extract_plain,
    ".md": extract_plain,
    ".docx": extract_docx,
}

__all__ = [
    "DOCUMENT_EXTENSIONS",
    "ExtractedDoc",
    "ExtractionError",
    "extract",
]


def extract(path: Path) -> ExtractedDoc:
    adapter = _ADAPTERS.get(path.suffix.lower())
    if adapter is None:
        raise UnsupportedFormat(f"지원하지 않는 형식: {path.suffix}")
    return adapter(path)
```

- [ ] **Step 6: 테스트 통과 확인**

Run: `pytest tests/ingest -v`
Expected: 7 passed

- [ ] **Step 7: 커밋**

```bash
git add notebook_rag/ingest/ tests/conftest.py tests/ingest/
git commit -m "feat(ingest): PDF/txt/docx 어댑터와 페이지 오프셋 추출"
```

---

### Task 4: 저장소 스키마와 FTS5 자동 동기화

**Files:**
- Create: `notebook_rag/storage/__init__.py`, `schema.py`, `db.py`
- Test: `tests/storage/test_schema.py`

**Interfaces:**
- Consumes: 없음
- Produces:
  - `connect(path: pathlib.Path | str) -> sqlite3.Connection` — 스키마 생성, 외래키 활성화, `row_factory = sqlite3.Row`
  - `FTS5Unavailable(RuntimeError)` — FTS5 미지원 시 발생
  - 테이블: `notebooks`, `notebook_folders`, `sources`, `chunks`, `chunks_fts`
  - `chunks`에 INSERT/DELETE 하면 트리거가 `chunks_fts`를 자동 갱신한다. 호출자는 FTS를 직접 건드리지 않는다.

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/storage/test_schema.py`:

```python
import sqlite3

import pytest

from notebook_rag.storage.db import connect


@pytest.fixture
def conn(tmp_path):
    connection = connect(tmp_path / "notebook.db")
    yield connection
    connection.close()


def _make_source(conn) -> int:
    conn.execute(
        "INSERT INTO notebooks (name, created_at) VALUES ('nb', '2026-08-12')"
    )
    cur = conn.execute(
        "INSERT INTO sources (notebook_id, path, status) VALUES (1, 'a.pdf', 'pending')"
    )
    conn.commit()
    return cur.lastrowid


def test_tables_exist(conn):
    names = {
        row["name"]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    assert {"notebooks", "notebook_folders", "sources", "chunks"} <= names


def test_inserting_chunk_populates_fts(conn):
    source_id = _make_source(conn)
    conn.execute(
        "INSERT INTO chunks (source_id, ord, text, page_start, page_end)"
        " VALUES (?, 0, 'radiant energy device', 1, 1)",
        (source_id,),
    )
    conn.commit()

    hits = conn.execute(
        "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH 'radiant'"
    ).fetchall()
    assert len(hits) == 1


def test_deleting_chunk_removes_it_from_fts(conn):
    source_id = _make_source(conn)
    conn.execute(
        "INSERT INTO chunks (source_id, ord, text, page_start, page_end)"
        " VALUES (?, 0, 'radiant energy device', 1, 1)",
        (source_id,),
    )
    conn.commit()
    conn.execute("DELETE FROM chunks WHERE source_id = ?", (source_id,))
    conn.commit()

    hits = conn.execute(
        "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH 'radiant'"
    ).fetchall()
    assert hits == []


def test_deleting_source_cascades_to_chunks(conn):
    source_id = _make_source(conn)
    conn.execute(
        "INSERT INTO chunks (source_id, ord, text, page_start, page_end)"
        " VALUES (?, 0, 'body', 1, 1)",
        (source_id,),
    )
    conn.commit()
    conn.execute("DELETE FROM sources WHERE id = ?", (source_id,))
    conn.commit()

    assert conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()["n"] == 0


def test_source_path_is_unique_per_notebook(conn):
    _make_source(conn)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO sources (notebook_id, path, status)"
            " VALUES (1, 'a.pdf', 'pending')"
        )


def test_bm25_ranking_is_available(conn):
    source_id = _make_source(conn)
    conn.executemany(
        "INSERT INTO chunks (source_id, ord, text, page_start, page_end)"
        " VALUES (?, ?, ?, 1, 1)",
        [(source_id, 0, "moray moray moray"), (source_id, 1, "moray once")],
    )
    conn.commit()

    rows = conn.execute(
        "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH 'moray'"
        " ORDER BY bm25(chunks_fts)"
    ).fetchall()
    assert [r["rowid"] for r in rows] == [1, 2]
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `pytest tests/storage -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'notebook_rag.storage'`

- [ ] **Step 3: schema.py 구현**

`notebook_rag/storage/schema.py`:

```python
"""DDL. chunks_fts는 외부 콘텐츠 테이블이라 트리거로만 갱신된다."""

SCHEMA = """
CREATE TABLE IF NOT EXISTS notebooks (
    id         INTEGER PRIMARY KEY,
    name       TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS notebook_folders (
    notebook_id INTEGER NOT NULL REFERENCES notebooks(id) ON DELETE CASCADE,
    path        TEXT NOT NULL,
    PRIMARY KEY (notebook_id, path)
);

CREATE TABLE IF NOT EXISTS sources (
    id          INTEGER PRIMARY KEY,
    notebook_id INTEGER NOT NULL REFERENCES notebooks(id) ON DELETE CASCADE,
    path        TEXT NOT NULL,
    sha256      TEXT,
    mtime       REAL,
    size        INTEGER,
    status      TEXT NOT NULL,
    error       TEXT,
    summary     TEXT,
    UNIQUE (notebook_id, path)
);

CREATE TABLE IF NOT EXISTS chunks (
    id         INTEGER PRIMARY KEY,
    source_id  INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    ord        INTEGER NOT NULL,
    text       TEXT NOT NULL,
    page_start INTEGER NOT NULL,
    page_end   INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source_id);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text,
    content='chunks',
    content_rowid='id',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text)
    VALUES ('delete', old.id, old.text);
END;

CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text)
    VALUES ('delete', old.id, old.text);
    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
END;
"""
```

- [ ] **Step 4: db.py 구현**

`notebook_rag/storage/db.py`:

```python
import sqlite3
from pathlib import Path

from notebook_rag.storage.schema import SCHEMA


class FTS5Unavailable(RuntimeError):
    """이 Python의 sqlite3가 FTS5 없이 빌드되었다."""


def _assert_fts5(conn: sqlite3.Connection) -> None:
    try:
        conn.execute("CREATE VIRTUAL TABLE _fts5_probe USING fts5(x)")
        conn.execute("DROP TABLE _fts5_probe")
    except sqlite3.OperationalError as exc:
        raise FTS5Unavailable(
            "이 Python의 sqlite3에 FTS5가 없습니다. "
            "python.org 배포판 또는 FTS5 포함 빌드를 사용하세요."
        ) from exc


def connect(path: Path | str) -> sqlite3.Connection:
    """스키마를 보장하고 커넥션을 돌려준다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    _assert_fts5(conn)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    conn.commit()
    return conn
```

- [ ] **Step 5: 테스트 통과 확인**

Run: `pytest tests/storage -v`
Expected: 6 passed

- [ ] **Step 6: 커밋**

```bash
git add notebook_rag/storage/ tests/storage/
git commit -m "feat(storage): SQLite 스키마와 FTS5 트리거 동기화"
```

---

### Task 5: 임베더 프로토콜과 Chroma 래퍼

**Files:**
- Create: `notebook_rag/indexing/__init__.py`, `embedder.py`, `vectors.py`
- Test: `tests/indexing/test_embedder.py`, `tests/indexing/test_vectors.py`

**Interfaces:**
- Consumes: `Chunk` (Task 1)
- Produces:
  - `Embedder` — `typing.Protocol`. 속성 `dimension: int`, 메서드 `embed(texts: list[str]) -> list[list[float]]`
  - `FakeEmbedder(dimension: int = 64)` — 텍스트 해시 기반 결정적 단위벡터. 네트워크·모델 불필요
  - `Bge3Embedder(model_name: str = "BAAI/bge-m3")` — `dimension = 1024`, 최초 `embed` 호출 시 모델을 지연 로드
  - `VectorStore(path: pathlib.Path, embedder: Embedder)` — 메서드 `add(chunks: list[Chunk]) -> None`, `delete_by_source(source_id: int) -> None`, `query(text: str, k: int) -> list[tuple[int, float]]` (chunk_id, 거리; 거리 오름차순)
  - `VectorStore.add`에 넘기는 `Chunk`는 `id`가 반드시 채워져 있어야 한다 (`None`이면 `ValueError`)

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/indexing/test_embedder.py`:

```python
import math

from notebook_rag.indexing.embedder import FakeEmbedder


def test_fake_embedder_is_deterministic():
    a = FakeEmbedder().embed(["moray device"])
    b = FakeEmbedder().embed(["moray device"])
    assert a == b


def test_fake_embedder_distinguishes_texts():
    vectors = FakeEmbedder().embed(["alpha", "beta"])
    assert vectors[0] != vectors[1]


def test_fake_embedder_respects_dimension():
    embedder = FakeEmbedder(dimension=16)
    assert embedder.dimension == 16
    assert len(embedder.embed(["x"])[0]) == 16


def test_fake_embedder_returns_unit_vectors():
    vector = FakeEmbedder().embed(["some text"])[0]
    assert math.isclose(math.sqrt(sum(v * v for v in vector)), 1.0, rel_tol=1e-9)


def test_fake_embedder_handles_empty_batch():
    assert FakeEmbedder().embed([]) == []
```

`tests/indexing/test_vectors.py`:

```python
import pytest

from notebook_rag.core.models import Chunk
from notebook_rag.indexing.embedder import FakeEmbedder
from notebook_rag.indexing.vectors import VectorStore


@pytest.fixture
def store(tmp_path):
    return VectorStore(tmp_path / "chroma", FakeEmbedder())


def _chunk(chunk_id: int, source_id: int, text: str) -> Chunk:
    return Chunk(
        id=chunk_id, source_id=source_id, ord=0, text=text, page_start=1, page_end=1
    )


def test_added_chunk_is_returned_by_query(store):
    store.add([_chunk(1, 10, "moray radiant energy device")])
    results = store.query("moray radiant energy device", k=5)
    assert [chunk_id for chunk_id, _ in results] == [1]


def test_delete_by_source_removes_only_that_source(store):
    store.add([_chunk(1, 10, "alpha text"), _chunk(2, 20, "beta text")])
    store.delete_by_source(10)
    remaining = {chunk_id for chunk_id, _ in store.query("text", k=10)}
    assert remaining == {2}


def test_delete_by_source_is_safe_when_nothing_matches(store):
    store.add([_chunk(1, 10, "alpha text")])
    store.delete_by_source(999)
    assert [chunk_id for chunk_id, _ in store.query("alpha text", k=5)] == [1]


def test_query_on_empty_store_returns_nothing(store):
    assert store.query("anything", k=5) == []


def test_add_rejects_chunk_without_id(store):
    with pytest.raises(ValueError, match="id"):
        store.add([_chunk(None, 10, "no id")])


def test_add_is_idempotent_for_same_id(store):
    store.add([_chunk(1, 10, "alpha")])
    store.add([_chunk(1, 10, "alpha revised")])
    assert len(store.query("alpha", k=10)) == 1
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `pytest tests/indexing -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'notebook_rag.indexing'`

- [ ] **Step 3: embedder.py 구현**

`notebook_rag/indexing/embedder.py`:

```python
"""임베더 추상화. 테스트는 FakeEmbedder로 돌아 모델 다운로드가 필요 없다."""

import hashlib
import math
from typing import Protocol


class Embedder(Protocol):
    dimension: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class FakeEmbedder:
    """텍스트 해시로 결정적 단위벡터를 만든다. 테스트 전용."""

    def __init__(self, dimension: int = 64) -> None:
        self.dimension = dimension

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            raw = hashlib.shake_256(text.encode("utf-8")).digest(self.dimension * 4)
            vector = [
                int.from_bytes(raw[i * 4 : (i + 1) * 4], "big") / 2**32 - 0.5
                for i in range(self.dimension)
            ]
            norm = math.sqrt(sum(v * v for v in vector)) or 1.0
            vectors.append([v / norm for v in vector])
        return vectors


class Bge3Embedder:
    """BGE-m3 로컬 임베더. 다국어라 한국어 자료도 처리한다."""

    dimension = 1024

    def __init__(self, model_name: str = "BAAI/bge-m3") -> None:
        self._model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name)
        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        return model.encode(texts, normalize_embeddings=True).tolist()
```

- [ ] **Step 4: vectors.py 구현**

`notebook_rag/indexing/vectors.py`:

```python
from pathlib import Path

import chromadb

from notebook_rag.core.models import Chunk
from notebook_rag.indexing.embedder import Embedder

_COLLECTION = "chunks"


class VectorStore:
    """Chroma 래퍼. 임베딩은 우리가 계산해서 넘긴다."""

    def __init__(self, path: Path, embedder: Embedder) -> None:
        path.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(path))
        self._collection = client.get_or_create_collection(
            _COLLECTION, metadata={"hnsw:space": "cosine"}
        )
        self._embedder = embedder

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        for chunk in chunks:
            if chunk.id is None:
                raise ValueError("VectorStore.add에는 id가 채워진 Chunk가 필요합니다")
        self._collection.upsert(
            ids=[str(c.id) for c in chunks],
            embeddings=self._embedder.embed([c.text for c in chunks]),
            metadatas=[{"source_id": c.source_id} for c in chunks],
        )

    def delete_by_source(self, source_id: int) -> None:
        self._collection.delete(where={"source_id": source_id})

    def query(self, text: str, k: int) -> list[tuple[int, float]]:
        if self._collection.count() == 0:
            return []
        result = self._collection.query(
            query_embeddings=self._embedder.embed([text]),
            n_results=min(k, self._collection.count()),
        )
        return list(zip(
            (int(i) for i in result["ids"][0]),
            result["distances"][0],
        ))
```

`notebook_rag/indexing/__init__.py`는 빈 파일로 생성한다.

- [ ] **Step 5: 테스트 통과 확인**

Run: `pytest tests/indexing -v`
Expected: 11 passed

- [ ] **Step 6: 커밋**

```bash
git add notebook_rag/indexing/ tests/indexing/
git commit -m "feat(indexing): 임베더 프로토콜과 Chroma 벡터 저장소"
```

---

### Task 6: 변경 감지 — 순수 diff 로직

**Files:**
- Create: `notebook_rag/indexing/manifest.py`
- Test: `tests/indexing/test_manifest.py`

**Interfaces:**
- Consumes: 없음 (`core`에도 의존하지 않는 순수 모듈)
- Produces:
  - `FileStat(path: str, mtime: float, size: int)` — frozen dataclass
  - `SourceRow(id: int, path: str, sha256: str | None, mtime: float | None, size: int | None)` — frozen dataclass
  - `StatDiff(added: list[FileStat], changed: list[tuple[SourceRow, FileStat]], removed: list[SourceRow], unchanged: list[SourceRow])` — frozen dataclass
  - `diff_by_stat(rows: list[SourceRow], files: list[FileStat]) -> StatDiff`
  - `detect_moves(added, removed, hashes: dict[str, str]) -> tuple[list[tuple[SourceRow, FileStat]], list[FileStat], list[SourceRow]]` — `(moved, still_added, still_removed)` 반환. `hashes`는 `FileStat.path → sha256`
  - **핵심 규약**: `SourceRow.mtime is None`이면 항상 `changed`로 분류한다. 인덱싱 도중 크래시한 소스가 재처리되는 메커니즘이다.

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/indexing/test_manifest.py`:

```python
from notebook_rag.indexing.manifest import (
    FileStat,
    SourceRow,
    detect_moves,
    diff_by_stat,
)


def _row(id_, path, sha="h", mtime=100.0, size=10):
    return SourceRow(id=id_, path=path, sha256=sha, mtime=mtime, size=size)


def test_unseen_file_is_added():
    diff = diff_by_stat([], [FileStat("a.pdf", 100.0, 10)])
    assert [f.path for f in diff.added] == ["a.pdf"]
    assert diff.changed == [] and diff.removed == [] and diff.unchanged == []


def test_identical_stat_is_unchanged():
    diff = diff_by_stat([_row(1, "a.pdf")], [FileStat("a.pdf", 100.0, 10)])
    assert [r.id for r in diff.unchanged] == [1]
    assert diff.changed == []


def test_new_mtime_marks_changed():
    diff = diff_by_stat([_row(1, "a.pdf")], [FileStat("a.pdf", 200.0, 10)])
    assert [(r.id, f.mtime) for r, f in diff.changed] == [(1, 200.0)]


def test_new_size_marks_changed():
    diff = diff_by_stat([_row(1, "a.pdf")], [FileStat("a.pdf", 100.0, 999)])
    assert [r.id for r, _ in diff.changed] == [1]


def test_null_mtime_always_marks_changed():
    """크래시로 매니페스트 커밋을 못 한 소스는 반드시 재처리된다."""
    row = SourceRow(id=1, path="a.pdf", sha256=None, mtime=None, size=None)
    diff = diff_by_stat([row], [FileStat("a.pdf", 100.0, 10)])
    assert [r.id for r, _ in diff.changed] == [1]


def test_missing_file_is_removed():
    diff = diff_by_stat([_row(1, "a.pdf")], [])
    assert [r.id for r in diff.removed] == [1]


def test_detect_moves_matches_by_hash():
    removed = [_row(1, "old/a.pdf", sha="deadbeef")]
    added = [FileStat("new/a.pdf", 100.0, 10)]
    moved, still_added, still_removed = detect_moves(
        added, removed, {"new/a.pdf": "deadbeef"}
    )
    assert [(r.id, f.path) for r, f in moved] == [(1, "new/a.pdf")]
    assert still_added == [] and still_removed == []


def test_detect_moves_leaves_unmatched_alone():
    removed = [_row(1, "old/a.pdf", sha="aaa")]
    added = [FileStat("new/b.pdf", 100.0, 10)]
    moved, still_added, still_removed = detect_moves(
        added, removed, {"new/b.pdf": "bbb"}
    )
    assert moved == []
    assert [f.path for f in still_added] == ["new/b.pdf"]
    assert [r.id for r in still_removed] == [1]


def test_detect_moves_pairs_each_removal_once():
    removed = [_row(1, "old/a.pdf", sha="same"), _row(2, "old/b.pdf", sha="same")]
    added = [FileStat("new/a.pdf", 100.0, 10)]
    moved, still_added, still_removed = detect_moves(
        added, removed, {"new/a.pdf": "same"}
    )
    assert len(moved) == 1
    assert still_added == []
    assert len(still_removed) == 1


def test_detect_moves_ignores_rows_without_hash():
    removed = [SourceRow(id=1, path="old/a.pdf", sha256=None, mtime=None, size=None)]
    added = [FileStat("new/a.pdf", 100.0, 10)]
    moved, still_added, still_removed = detect_moves(
        added, removed, {"new/a.pdf": "deadbeef"}
    )
    assert moved == []
    assert len(still_added) == 1 and len(still_removed) == 1
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `pytest tests/indexing/test_manifest.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'notebook_rag.indexing.manifest'`

- [ ] **Step 3: 최소 구현 작성**

`notebook_rag/indexing/manifest.py`:

```python
"""변경 감지. 파일시스템을 만지지 않는 순수 함수만 있다."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FileStat:
    path: str
    mtime: float
    size: int


@dataclass(frozen=True)
class SourceRow:
    id: int
    path: str
    sha256: str | None
    mtime: float | None
    size: int | None


@dataclass(frozen=True)
class StatDiff:
    added: list[FileStat] = field(default_factory=list)
    changed: list[tuple[SourceRow, FileStat]] = field(default_factory=list)
    removed: list[SourceRow] = field(default_factory=list)
    unchanged: list[SourceRow] = field(default_factory=list)


def diff_by_stat(rows: list[SourceRow], files: list[FileStat]) -> StatDiff:
    """1단계 감지. mtime/size만 보고 해싱은 하지 않는다.

    mtime이 NULL인 행은 인덱싱 중 크래시한 소스이므로 항상 changed로 본다.
    """
    by_path = {row.path: row for row in rows}
    matched: set[str] = set()
    diff = StatDiff()

    for stat in files:
        row = by_path.get(stat.path)
        if row is None:
            diff.added.append(stat)
            continue
        matched.add(stat.path)
        if row.mtime is None or row.mtime != stat.mtime or row.size != stat.size:
            diff.changed.append((row, stat))
        else:
            diff.unchanged.append(row)

    diff.removed.extend(row for row in rows if row.path not in matched)
    return diff


def detect_moves(
    added: list[FileStat],
    removed: list[SourceRow],
    hashes: dict[str, str],
) -> tuple[list[tuple[SourceRow, FileStat]], list[FileStat], list[SourceRow]]:
    """2단계 감지. 해시가 같으면 이동으로 보고 재임베딩하지 않는다."""
    pool: dict[str, list[SourceRow]] = {}
    for row in removed:
        if row.sha256 is not None:
            pool.setdefault(row.sha256, []).append(row)

    moved: list[tuple[SourceRow, FileStat]] = []
    still_added: list[FileStat] = []
    matched_ids: set[int] = set()

    for stat in added:
        candidates = pool.get(hashes.get(stat.path, ""))
        if candidates:
            row = candidates.pop(0)
            moved.append((row, stat))
            matched_ids.add(row.id)
        else:
            still_added.append(stat)

    still_removed = [row for row in removed if row.id not in matched_ids]
    return moved, still_added, still_removed
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `pytest tests/indexing/test_manifest.py -v`
Expected: 10 passed

- [ ] **Step 5: 커밋**

```bash
git add notebook_rag/indexing/manifest.py tests/indexing/test_manifest.py
git commit -m "feat(indexing): stat 기반 변경 감지와 해시 기반 이동 판정"
```

---

### Task 7: 폴더 스캐너와 파일 해싱

**Files:**
- Create: `notebook_rag/indexing/scanner.py`
- Test: `tests/indexing/test_scanner.py`

**Interfaces:**
- Consumes: `FileStat` (Task 6), `DOCUMENT_EXTENSIONS` (Task 3)
- Produces:
  - `scan_folders(folders: list[str]) -> list[FileStat]` — 재귀 순회. `DOCUMENT_EXTENSIONS`만 포함. `FileStat.path`는 절대 경로 문자열. 존재하지 않는 폴더는 조용히 건너뛴다. 결과는 `path` 오름차순 정렬
  - `hash_file(path: str) -> str` — sha256 hex, 1MB 청크 스트리밍

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/indexing/test_scanner.py`:

```python
import hashlib
from pathlib import Path

from notebook_rag.indexing.scanner import hash_file, scan_folders


def test_scan_includes_only_document_extensions(tmp_path):
    (tmp_path / "a.pdf").write_bytes(b"x")
    (tmp_path / "b.txt").write_text("x")
    (tmp_path / "c.hwp").write_bytes(b"x")
    (tmp_path / "d.gif").write_bytes(b"x")
    (tmp_path / "e.zip").write_bytes(b"x")

    names = {Path(s.path).name for s in scan_folders([str(tmp_path)])}
    assert names == {"a.pdf", "b.txt", "c.hwp"}


def test_scan_recurses_into_subfolders(tmp_path):
    nested = tmp_path / "sub" / "deep"
    nested.mkdir(parents=True)
    (nested / "a.pdf").write_bytes(b"x")
    assert len(scan_folders([str(tmp_path)])) == 1


def test_scan_reports_mtime_and_size(tmp_path):
    target = tmp_path / "a.txt"
    target.write_text("hello")
    stat = scan_folders([str(tmp_path)])[0]
    assert stat.size == 5
    assert stat.mtime == target.stat().st_mtime


def test_scan_skips_missing_folder(tmp_path):
    assert scan_folders([str(tmp_path / "nope")]) == []


def test_scan_deduplicates_overlapping_folders(tmp_path):
    (tmp_path / "a.pdf").write_bytes(b"x")
    results = scan_folders([str(tmp_path), str(tmp_path)])
    assert len(results) == 1


def test_scan_result_is_sorted(tmp_path):
    for name in ("c.txt", "a.txt", "b.txt"):
        (tmp_path / name).write_text("x")
    paths = [s.path for s in scan_folders([str(tmp_path)])]
    assert paths == sorted(paths)


def test_hash_file_matches_hashlib(tmp_path):
    target = tmp_path / "a.bin"
    payload = b"radiant energy" * 1000
    target.write_bytes(payload)
    assert hash_file(str(target)) == hashlib.sha256(payload).hexdigest()
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `pytest tests/indexing/test_scanner.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'notebook_rag.indexing.scanner'`

- [ ] **Step 3: 최소 구현 작성**

`notebook_rag/indexing/scanner.py`:

```python
"""파일시스템 순회. 여기서만 디스크를 만진다."""

import hashlib
from pathlib import Path

from notebook_rag.indexing.manifest import FileStat
from notebook_rag.ingest import DOCUMENT_EXTENSIONS

_HASH_CHUNK = 1024 * 1024


def scan_folders(folders: list[str]) -> list[FileStat]:
    seen: dict[str, FileStat] = {}
    for folder in folders:
        root = Path(folder)
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix.lower() not in DOCUMENT_EXTENSIONS:
                continue
            resolved = str(path.resolve())
            if resolved in seen:
                continue
            stat = path.stat()
            seen[resolved] = FileStat(
                path=resolved, mtime=stat.st_mtime, size=stat.st_size
            )
    return sorted(seen.values(), key=lambda s: s.path)


def hash_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(_HASH_CHUNK):
            digest.update(block)
    return digest.hexdigest()
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `pytest tests/indexing/test_scanner.py -v`
Expected: 7 passed

- [ ] **Step 5: 커밋**

```bash
git add notebook_rag/indexing/scanner.py tests/indexing/test_scanner.py
git commit -m "feat(indexing): 문서 확장자 필터링 폴더 스캐너"
```

---

### Task 8: sync — 멱등 갱신과 실패 격리

**Files:**
- Create: `notebook_rag/indexing/sync.py`
- Test: `tests/indexing/test_sync.py`

**Interfaces:**
- Consumes: `SyncReport` `SourceStatus` (Task 1), `chunk_document` (Task 2), `extract` + 예외 (Task 3), `connect` (Task 4), `VectorStore` (Task 5), `diff_by_stat` `detect_moves` `SourceRow` (Task 6), `scan_folders` `hash_file` (Task 7)
- Produces:
  - `create_notebook(conn, name: str, folders: list[str]) -> int` — notebook id 반환
  - `list_notebooks(conn) -> list[sqlite3.Row]` — `id`, `name` 컬럼
  - `sync(conn, notebook_id: int, vectors: VectorStore, extract_fn=extract) -> SyncReport`
  - `extract_fn`은 테스트에서 크래시를 주입하기 위한 이음새다.

**멱등 갱신 순서 (반드시 지킬 것):**
1. 소스 행 확보 — 신규면 `status='pending'`, `sha256/mtime/size`는 `NULL`로 INSERT 후 커밋
2. 기존 청크를 SQLite에서 DELETE (트리거가 FTS 정리) + `vectors.delete_by_source`
3. 추출 → 청킹 → chunks INSERT → `vectors.add`
4. **마지막에** `sha256/mtime/size/status='ok'` UPDATE 후 커밋

3단계에서 죽으면 매니페스트가 `NULL`로 남아 다음 실행에서 `changed`로 재분류된다. 실패한 소스도 stat은 기록해서 매 실행마다 재시도하지 않는다.

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/indexing/test_sync.py`:

```python
import pytest

from notebook_rag.indexing.embedder import FakeEmbedder
from notebook_rag.indexing.sync import create_notebook, sync
from notebook_rag.indexing.vectors import VectorStore
from notebook_rag.ingest import extract
from notebook_rag.ingest.base import CorruptFile
from notebook_rag.storage.db import connect


@pytest.fixture
def env(tmp_path):
    conn = connect(tmp_path / "notebook.db")
    vectors = VectorStore(tmp_path / "chroma", FakeEmbedder())
    docs = tmp_path / "docs"
    docs.mkdir()
    notebook_id = create_notebook(conn, "nb", [str(docs)])
    yield conn, vectors, docs, notebook_id
    conn.close()


def _chunk_count(conn) -> int:
    return conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()["n"]


def _status(conn, name: str) -> tuple[str, str | None]:
    row = conn.execute(
        "SELECT status, error FROM sources WHERE path LIKE ?", (f"%{name}",)
    ).fetchone()
    return row["status"], row["error"]


def test_new_file_is_indexed(env):
    conn, vectors, docs, nb = env
    (docs / "a.txt").write_text("radiant energy device", encoding="utf-8")

    report = sync(conn, nb, vectors)

    assert report.new == 1
    assert _chunk_count(conn) == 1
    assert _status(conn, "a.txt")[0] == "ok"


def test_unchanged_file_is_not_reindexed(env):
    conn, vectors, docs, nb = env
    (docs / "a.txt").write_text("body", encoding="utf-8")
    sync(conn, nb, vectors)

    report = sync(conn, nb, vectors)

    assert report.new == 0 and report.updated == 0


def test_modified_file_replaces_old_chunks(env):
    conn, vectors, docs, nb = env
    target = docs / "a.txt"
    target.write_text("a" * 2000, encoding="utf-8")
    sync(conn, nb, vectors)
    before = _chunk_count(conn)

    target.write_text("short", encoding="utf-8")
    report = sync(conn, nb, vectors)

    assert report.updated == 1
    assert _chunk_count(conn) == 1 < before


def test_deleted_file_removes_chunks(env):
    conn, vectors, docs, nb = env
    target = docs / "a.txt"
    target.write_text("body", encoding="utf-8")
    sync(conn, nb, vectors)

    target.unlink()
    report = sync(conn, nb, vectors)

    assert report.deleted == 1
    assert _chunk_count(conn) == 0


def test_moved_file_is_not_reembedded(env):
    conn, vectors, docs, nb = env
    (docs / "a.txt").write_text("body", encoding="utf-8")
    sync(conn, nb, vectors)
    chunk_ids_before = [
        r["id"] for r in conn.execute("SELECT id FROM chunks ORDER BY id")
    ]

    nested = docs / "sub"
    nested.mkdir()
    (docs / "a.txt").rename(nested / "a.txt")
    report = sync(conn, nb, vectors)

    assert report.moved == 1
    assert report.new == 0 and report.updated == 0
    chunk_ids_after = [
        r["id"] for r in conn.execute("SELECT id FROM chunks ORDER BY id")
    ]
    assert chunk_ids_after == chunk_ids_before


def test_unsupported_format_is_recorded_as_failed(env):
    conn, vectors, docs, nb = env
    (docs / "doc.hwp").write_bytes(b"\x00")

    report = sync(conn, nb, vectors)

    assert report.failed == 1
    status, error = _status(conn, "doc.hwp")
    assert status == "failed"
    assert "지원하지 않는 형식" in error


def test_scanned_pdf_is_recorded_as_skipped(env, make_pdf):
    conn, vectors, docs, nb = env
    scanned = make_pdf("scan.pdf", ["", ""])
    scanned.rename(docs / "scan.pdf")

    report = sync(conn, nb, vectors)

    assert report.skipped == 1
    assert _status(conn, "scan.pdf")[0] == "skipped"


def test_failed_file_is_not_retried_next_run(env):
    conn, vectors, docs, nb = env
    (docs / "doc.hwp").write_bytes(b"\x00")
    sync(conn, nb, vectors)

    report = sync(conn, nb, vectors)

    assert report.failed == 0


def test_one_bad_file_does_not_stop_the_batch(env):
    conn, vectors, docs, nb = env
    (docs / "good.txt").write_text("body", encoding="utf-8")
    (docs / "bad.hwp").write_bytes(b"\x00")

    report = sync(conn, nb, vectors)

    assert report.new == 1 and report.failed == 1
    assert _status(conn, "good.txt")[0] == "ok"


def test_crash_midway_leaves_no_orphan_chunks(env):
    conn, vectors, docs, nb = env
    (docs / "a.txt").write_text("body", encoding="utf-8")

    def exploding_extract(path):
        raise KeyboardInterrupt("사용자가 중단")

    with pytest.raises(KeyboardInterrupt):
        sync(conn, nb, vectors, extract_fn=exploding_extract)

    # 매니페스트가 커밋되지 않았으므로 다음 실행에서 재처리된다
    report = sync(conn, nb, vectors, extract_fn=extract)

    assert report.updated + report.new == 1
    assert _chunk_count(conn) == 1
    assert _status(conn, "a.txt")[0] == "ok"


def test_crash_after_partial_insert_does_not_duplicate_chunks(env):
    conn, vectors, docs, nb = env
    (docs / "a.txt").write_text("a" * 2000, encoding="utf-8")
    sync(conn, nb, vectors)
    count_after_clean_run = _chunk_count(conn)

    # 매니페스트를 강제로 무효화 = 크래시 직후 상태 재현
    conn.execute("UPDATE sources SET mtime = NULL, sha256 = NULL")
    conn.commit()

    sync(conn, nb, vectors)

    assert _chunk_count(conn) == count_after_clean_run


def test_report_summary_line_reflects_run(env):
    conn, vectors, docs, nb = env
    (docs / "a.txt").write_text("body", encoding="utf-8")
    (docs / "bad.hwp").write_bytes(b"\x00")

    report = sync(conn, nb, vectors)

    assert report.summary_line() == "신규 1 · 실패 1"


def test_corrupt_file_error_is_stored(env):
    conn, vectors, docs, nb = env
    (docs / "a.txt").write_text("body", encoding="utf-8")

    def failing_extract(path):
        raise CorruptFile("읽기 실패")

    report = sync(conn, nb, vectors, extract_fn=failing_extract)

    assert report.failed == 1
    assert _status(conn, "a.txt")[1] == "읽기 실패"
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `pytest tests/indexing/test_sync.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'notebook_rag.indexing.sync'`

- [ ] **Step 3: 최소 구현 작성**

`notebook_rag/indexing/sync.py`:

```python
"""인덱싱 오케스트레이션. 소스 단위 멱등 갱신과 실패 격리를 책임진다."""

import sqlite3
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from notebook_rag.core.chunking import chunk_document
from notebook_rag.core.models import SourceStatus, SyncReport
from notebook_rag.indexing.manifest import FileStat, SourceRow, detect_moves, diff_by_stat
from notebook_rag.indexing.scanner import hash_file, scan_folders
from notebook_rag.indexing.vectors import VectorStore
from notebook_rag.ingest import extract
from notebook_rag.ingest.base import ExtractionError, ScannedDocument


def create_notebook(conn: sqlite3.Connection, name: str, folders: list[str]) -> int:
    cursor = conn.execute(
        "INSERT INTO notebooks (name, created_at) VALUES (?, ?)",
        (name, datetime.now(timezone.utc).isoformat()),
    )
    notebook_id = cursor.lastrowid
    conn.executemany(
        "INSERT INTO notebook_folders (notebook_id, path) VALUES (?, ?)",
        [(notebook_id, folder) for folder in folders],
    )
    conn.commit()
    return notebook_id


def list_notebooks(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute("SELECT id, name FROM notebooks ORDER BY id").fetchall()


def _folders(conn: sqlite3.Connection, notebook_id: int) -> list[str]:
    rows = conn.execute(
        "SELECT path FROM notebook_folders WHERE notebook_id = ?", (notebook_id,)
    ).fetchall()
    return [row["path"] for row in rows]


def _source_rows(conn: sqlite3.Connection, notebook_id: int) -> list[SourceRow]:
    rows = conn.execute(
        "SELECT id, path, sha256, mtime, size FROM sources WHERE notebook_id = ?",
        (notebook_id,),
    ).fetchall()
    return [
        SourceRow(
            id=r["id"], path=r["path"], sha256=r["sha256"], mtime=r["mtime"], size=r["size"]
        )
        for r in rows
    ]


def _ensure_source(conn: sqlite3.Connection, notebook_id: int, path: str) -> int:
    """매니페스트 컬럼을 NULL로 둔 채 행만 확보한다. 크래시 시 재처리의 근거."""
    row = conn.execute(
        "SELECT id FROM sources WHERE notebook_id = ? AND path = ?",
        (notebook_id, path),
    ).fetchone()
    if row is not None:
        source_id = row["id"]
        conn.execute(
            "UPDATE sources SET sha256 = NULL, mtime = NULL, size = NULL,"
            " status = ?, error = NULL WHERE id = ?",
            (SourceStatus.PENDING.value, source_id),
        )
    else:
        cursor = conn.execute(
            "INSERT INTO sources (notebook_id, path, status) VALUES (?, ?, ?)",
            (notebook_id, path, SourceStatus.PENDING.value),
        )
        source_id = cursor.lastrowid
    conn.commit()
    return source_id


def _purge_chunks(conn: sqlite3.Connection, vectors: VectorStore, source_id: int) -> None:
    conn.execute("DELETE FROM chunks WHERE source_id = ?", (source_id,))
    conn.commit()
    vectors.delete_by_source(source_id)


def _commit_manifest(
    conn: sqlite3.Connection,
    source_id: int,
    stat: FileStat,
    sha: str,
    status: SourceStatus,
    error: str | None = None,
) -> None:
    conn.execute(
        "UPDATE sources SET sha256 = ?, mtime = ?, size = ?, status = ?, error = ?"
        " WHERE id = ?",
        (sha, stat.mtime, stat.size, status.value, error, source_id),
    )
    conn.commit()


def _index_source(
    conn: sqlite3.Connection,
    vectors: VectorStore,
    notebook_id: int,
    stat: FileStat,
    sha: str,
    extract_fn,
) -> SourceStatus:
    source_id = _ensure_source(conn, notebook_id, stat.path)
    _purge_chunks(conn, vectors, source_id)

    try:
        doc = extract_fn(Path(stat.path))
    except ExtractionError as exc:
        status = (
            SourceStatus.SKIPPED
            if isinstance(exc, ScannedDocument)
            else SourceStatus.FAILED
        )
        # 실패해도 stat을 기록해 매 실행마다 재시도하지 않는다
        _commit_manifest(conn, source_id, stat, sha, status, str(exc))
        return status

    chunks = chunk_document(doc.text, doc.page_starts, source_id=source_id)
    stored = []
    for chunk in chunks:
        cursor = conn.execute(
            "INSERT INTO chunks (source_id, ord, text, page_start, page_end)"
            " VALUES (?, ?, ?, ?, ?)",
            (source_id, chunk.ord, chunk.text, chunk.page_start, chunk.page_end),
        )
        stored.append(replace(chunk, id=cursor.lastrowid))
    conn.commit()
    vectors.add(stored)

    _commit_manifest(conn, source_id, stat, sha, SourceStatus.OK)
    return SourceStatus.OK


def sync(
    conn: sqlite3.Connection,
    notebook_id: int,
    vectors: VectorStore,
    extract_fn=extract,
) -> SyncReport:
    report = SyncReport()

    files = scan_folders(_folders(conn, notebook_id))
    diff = diff_by_stat(_source_rows(conn, notebook_id), files)

    hashes = {stat.path: hash_file(stat.path) for stat in diff.added}
    moved, still_added, still_removed = detect_moves(diff.added, diff.removed, hashes)

    for row, stat in moved:
        conn.execute(
            "UPDATE sources SET path = ?, mtime = ?, size = ? WHERE id = ?",
            (stat.path, stat.mtime, stat.size, row.id),
        )
        conn.commit()
        report.moved += 1

    for row in still_removed:
        vectors.delete_by_source(row.id)
        conn.execute("DELETE FROM sources WHERE id = ?", (row.id,))
        conn.commit()
        report.deleted += 1

    work = [(stat, True) for stat in still_added]
    work += [(stat, False) for _, stat in diff.changed]

    for stat, is_new in work:
        sha = hashes.get(stat.path) or hash_file(stat.path)
        status = _index_source(conn, vectors, notebook_id, stat, sha, extract_fn)
        if status is SourceStatus.OK:
            if is_new:
                report.new += 1
            else:
                report.updated += 1
        elif status is SourceStatus.SKIPPED:
            report.skipped += 1
        else:
            report.failed += 1

    return report
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `pytest tests/indexing/test_sync.py -v`
Expected: 13 passed

- [ ] **Step 5: 전체 스위트 확인**

Run: `pytest -v`
Expected: 모든 테스트 통과. 네트워크 접근이나 모델 다운로드가 일어나지 않아야 한다.

- [ ] **Step 6: 커밋**

```bash
git add notebook_rag/indexing/sync.py tests/indexing/test_sync.py
git commit -m "feat(indexing): 멱등 갱신과 실패 격리를 갖춘 동기화"
```

---

### Task 9: CLI로 실제 코퍼스 인덱싱

**Files:**
- Create: `notebook_rag/cli.py`, `notebook_rag/__main__.py`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: `create_notebook` `list_notebooks` `sync` (Task 8), `connect` (Task 4), `FakeEmbedder` `Bge3Embedder` (Task 5), `VectorStore` (Task 5)
- Produces:
  - `main(argv: list[str] | None = None) -> int` — 종료 코드 반환
  - 명령: `notebook create <name> <folder>...`, `notebook list`, `index <name>`
  - 옵션: `--data-dir PATH` (기본 `./data`), `--fake-embedder` (모델 없이 배선 확인용)

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_cli.py`:

```python
from notebook_rag.cli import main


def test_create_and_list_notebook(tmp_path, capsys):
    docs = tmp_path / "docs"
    docs.mkdir()
    data = str(tmp_path / "data")

    assert main(["--data-dir", data, "notebook", "create", "rex", str(docs)]) == 0
    assert main(["--data-dir", data, "notebook", "list"]) == 0

    assert "rex" in capsys.readouterr().out


def test_index_reports_summary(tmp_path, capsys):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("radiant energy device", encoding="utf-8")
    data = str(tmp_path / "data")
    main(["--data-dir", data, "notebook", "create", "rex", str(docs)])

    exit_code = main(["--data-dir", data, "--fake-embedder", "index", "rex"])

    assert exit_code == 0
    assert "신규 1" in capsys.readouterr().out


def test_index_lists_problem_sources(tmp_path, capsys):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "bad.hwp").write_bytes(b"\x00")
    data = str(tmp_path / "data")
    main(["--data-dir", data, "notebook", "create", "rex", str(docs)])

    main(["--data-dir", data, "--fake-embedder", "index", "rex"])

    out = capsys.readouterr().out
    assert "bad.hwp" in out
    assert "지원하지 않는 형식" in out


def test_index_unknown_notebook_returns_error(tmp_path, capsys):
    data = str(tmp_path / "data")
    assert main(["--data-dir", data, "--fake-embedder", "index", "nope"]) == 1
    assert "찾을 수 없습니다" in capsys.readouterr().out
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `pytest tests/test_cli.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'notebook_rag.cli'`

- [ ] **Step 3: 최소 구현 작성**

`notebook_rag/cli.py`:

```python
"""로컬 CLI. UI가 붙기 전까지 인덱싱을 확인하는 창구."""

import argparse
import sys
from pathlib import Path

from notebook_rag.indexing.embedder import Bge3Embedder, FakeEmbedder
from notebook_rag.indexing.sync import create_notebook, list_notebooks, sync
from notebook_rag.indexing.vectors import VectorStore
from notebook_rag.storage.db import connect


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="notebook_rag")
    parser.add_argument("--data-dir", default="./data", help="DB와 벡터 저장 위치")
    parser.add_argument(
        "--fake-embedder",
        action="store_true",
        help="실제 모델 없이 배선만 확인 (검색 품질 없음)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    notebook = sub.add_parser("notebook", help="노트북 관리")
    notebook_sub = notebook.add_subparsers(dest="notebook_command", required=True)
    create = notebook_sub.add_parser("create", help="노트북 생성")
    create.add_argument("name")
    create.add_argument("folders", nargs="+")
    notebook_sub.add_parser("list", help="노트북 목록")

    index = sub.add_parser("index", help="노트북 인덱싱")
    index.add_argument("name")
    return parser


def _print_problems(conn, notebook_id: int) -> None:
    rows = conn.execute(
        "SELECT path, status, error FROM sources"
        " WHERE notebook_id = ? AND status IN ('failed', 'skipped')"
        " ORDER BY path",
        (notebook_id,),
    ).fetchall()
    if not rows:
        return
    print("\n처리하지 못한 파일:")
    for row in rows:
        print(f"  [{row['status']}] {Path(row['path']).name} — {row['error']}")


def main(argv: list[str] | None = None) -> int:
    # 한국어 로케일 Windows 콘솔은 cp949라 출력에 쓰는 문자 일부가 인코딩되지 않는다.
    # pytest의 캡처 객체는 reconfigure가 없을 수 있어 hasattr로 막는다.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = _build_parser().parse_args(argv)
    data_dir = Path(args.data_dir)
    conn = connect(data_dir / "notebook.db")

    try:
        if args.command == "notebook":
            if args.notebook_command == "create":
                notebook_id = create_notebook(
                    conn, args.name, [str(Path(f).resolve()) for f in args.folders]
                )
                print(f"노트북 '{args.name}' 생성 (id={notebook_id})")
            else:
                for row in list_notebooks(conn):
                    print(f"{row['id']}\t{row['name']}")
            return 0

        row = conn.execute(
            "SELECT id FROM notebooks WHERE name = ?", (args.name,)
        ).fetchone()
        if row is None:
            print(f"노트북 '{args.name}'을 찾을 수 없습니다")
            return 1

        embedder = FakeEmbedder() if args.fake_embedder else Bge3Embedder()
        vectors = VectorStore(data_dir / "chroma", embedder)
        report = sync(conn, row["id"], vectors)
        print(report.summary_line())
        _print_problems(conn, row["id"])
        return 0
    finally:
        conn.close()
```

`notebook_rag/__main__.py`:

```python
import sys

from notebook_rag.cli import main

sys.exit(main())
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `pytest tests/test_cli.py -v`
Expected: 4 passed

- [ ] **Step 5: 전체 스위트 확인**

Run: `pytest -v`
Expected: 전체 통과 (모델 다운로드 없음)

- [ ] **Step 6: 실제 코퍼스로 수동 확인**

```bash
pip install -e ".[embeddings]"
python -m notebook_rag notebook create rex "C:/Users/ZAKAR/Documents/Ancient Wisdoms/Rexresearch"
python -m notebook_rag index rex
```

기대: BGE-m3 최초 다운로드 후 인덱싱이 진행되고, `신규 N · 건너뜀 M · 실패 K` 형태의 요약과 처리하지 못한 파일 목록(스캔본 PDF, HWP 21개)이 출력된다. 두 번째로 `index rex`를 실행하면 `변경 없음`이 나와야 한다.

- [ ] **Step 7: 커밋**

```bash
git add notebook_rag/cli.py notebook_rag/__main__.py tests/test_cli.py
git commit -m "feat(cli): 노트북 생성과 인덱싱 명령"
```

---

## 완료 판정

- [ ] `pytest` 전체 통과 — 네트워크·API 키·모델 다운로드 없음
- [ ] `python -m notebook_rag index rex`가 Rexresearch 코퍼스를 인덱싱하고 요약을 출력
- [ ] 재실행 시 `변경 없음` 출력 (변경 감지 동작 확인)
- [ ] 스캔본 PDF와 HWP가 목록에 사유와 함께 표시 (조용한 누락 없음)

## 다음 계획

계획 2(하이브리드 검색)가 이 결과물 위에 올라간다. 그때 `core/fusion.py`(RRF)와 `retrieval/`을 만들고, `chunks_fts`의 `bm25()`와 `VectorStore.query()`를 융합한다. `tests/eval/golden.yaml` 평가 세트도 그 계획에 포함된다.
