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


def test_crash_before_any_insert_is_reprocessed_next_run(env):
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


def test_crash_while_reindexing_existing_file_leaves_no_orphans(env):
    conn, vectors, docs, nb = env
    target = docs / "a.txt"
    target.write_text("a" * 2000, encoding="utf-8")
    sync(conn, nb, vectors)
    clean_count = _chunk_count(conn)
    assert clean_count > 1  # 다중 청크라야 부분 삽입이 의미가 있다

    target.write_text("b" * 2000, encoding="utf-8")

    def exploding_extract(path):
        raise KeyboardInterrupt("재인덱싱 중 중단")

    with pytest.raises(KeyboardInterrupt):
        sync(conn, nb, vectors, extract_fn=exploding_extract)

    # 크래시 시점에 기존 청크는 이미 purge됐고 매니페스트는 커밋되지 않았다
    assert _chunk_count(conn) == 0

    report = sync(conn, nb, vectors, extract_fn=extract)

    assert _chunk_count(conn) == clean_count
    assert _status(conn, "a.txt")[0] == "ok"


def test_vector_ids_pair_with_their_own_chunk_text(env):
    conn, vectors, docs, nb = env
    # 청크마다 뚜렷이 다른 본문이 들어가도록 충분히 길게 만든다
    (docs / "a.txt").write_text("X" * 900 + "Y" * 900, encoding="utf-8")
    sync(conn, nb, vectors)

    rows = conn.execute(
        "SELECT id, text FROM chunks ORDER BY ord"
    ).fetchall()
    assert len(rows) > 1

    for row in rows:
        hits = vectors.query(row["text"], k=1)
        assert hits[0][0] == row["id"]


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
