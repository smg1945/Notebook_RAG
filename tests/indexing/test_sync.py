import pytest

from notebook_rag.indexing.embedder import FakeEmbedder
from notebook_rag.indexing.sync import IndexConfigMismatch, create_notebook, sync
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


# --- 인덱스 설정 지문 -------------------------------------------------------


def _config(conn, notebook_id: int) -> tuple:
    row = conn.execute(
        "SELECT embedder_name, embedding_dim, chunk_size, chunk_overlap"
        " FROM notebooks WHERE id = ?",
        (notebook_id,),
    ).fetchone()
    return tuple(row)


def test_first_sync_records_the_index_config(env):
    conn, vectors, docs, nb = env
    assert _config(conn, nb) == (None, None, None, None)
    (docs / "a.txt").write_text("body", encoding="utf-8")

    sync(conn, nb, vectors)

    assert _config(conn, nb) == ("fake", 64, 800, 120)


def test_matching_config_proceeds_normally(env):
    conn, vectors, docs, nb = env
    (docs / "a.txt").write_text("body", encoding="utf-8")
    sync(conn, nb, vectors)

    (docs / "b.txt").write_text("another body", encoding="utf-8")
    report = sync(conn, nb, vectors)

    assert report.new == 1


def test_different_embedder_after_fake_run_raises_instead_of_no_op(env, tmp_path):
    """--fake-embedder로 채운 인덱스를 진짜 임베더가 조용히 이어받으면 안 된다."""
    conn, vectors, docs, nb = env
    (docs / "a.txt").write_text("body", encoding="utf-8")
    sync(conn, nb, vectors)

    other = VectorStore(tmp_path / "chroma2", FakeEmbedder(dimension=32))
    with pytest.raises(IndexConfigMismatch) as excinfo:
        sync(conn, nb, other)

    message = str(excinfo.value)
    assert "fake" in message and "64" in message and "32" in message
    # 설정은 덮어써지지 않았다
    assert _config(conn, nb) == ("fake", 64, 800, 120)


def test_changed_chunk_size_raises(env):
    conn, vectors, docs, nb = env
    (docs / "a.txt").write_text("body", encoding="utf-8")
    sync(conn, nb, vectors)

    with pytest.raises(IndexConfigMismatch, match="청크"):
        sync(conn, nb, vectors, chunk_size=400)


def test_reindex_recovers_from_config_mismatch(env):
    conn, vectors, docs, nb = env
    (docs / "a.txt").write_text("a" * 2000, encoding="utf-8")
    sync(conn, nb, vectors)
    chunks_before = _chunk_count(conn)
    assert chunks_before > 1

    report = sync(conn, nb, vectors, chunk_size=400, chunk_overlap=40, reindex=True)

    assert report.new == 1  # 변경 없음이 아니라 전부 재처리
    assert _config(conn, nb) == ("fake", 64, 400, 40)
    # 옛 청크가 남았다면 총량이 새 설정의 결과보다 커진다
    lengths = [
        len(r["text"]) for r in conn.execute("SELECT text FROM chunks ORDER BY ord")
    ]
    assert _chunk_count(conn) == len(lengths) > chunks_before
    assert max(lengths) <= 400
    assert _status(conn, "a.txt")[0] == "ok"
    # 새 설정이 기록됐으니 다음 실행은 그냥 통과한다
    assert sync(conn, nb, vectors, chunk_size=400, chunk_overlap=40).new == 0


def test_reindex_reprocesses_even_when_nothing_changed(env):
    conn, vectors, docs, nb = env
    (docs / "a.txt").write_text("body", encoding="utf-8")
    sync(conn, nb, vectors)

    report = sync(conn, nb, vectors, reindex=True)

    assert report.new == 1
    assert _chunk_count(conn) == 1


def test_reindex_drops_vectors_of_files_that_disappeared(env):
    conn, vectors, docs, nb = env
    target = docs / "a.txt"
    target.write_text("moray radiant energy", encoding="utf-8")
    sync(conn, nb, vectors)

    target.unlink()
    sync(conn, nb, vectors, reindex=True)

    assert _chunk_count(conn) == 0
    assert vectors.query("moray radiant energy", k=5) == []


def test_reindex_with_new_dimension_reuses_chroma_dir_and_succeeds(env, tmp_path):
    """실전 재현: fake-embedder(64차원)로 채운 뒤 다른 차원 임베더로 재인덱싱한다.

    Chroma 컬렉션은 첫 삽입에서 차원이 고정되고, 레코드를 모두 지워도
    차원은 리셋되지 않는다. 같은 chroma 디렉터리를 재사용하는 이 테스트는
    컬렉션을 임베더 차원별로 분리하지 않으면(변경 A) 재인덱싱이
    "Collection expecting embedding with dimension of 64, got 128"로
    실패하는 것을 그대로 재현한다.
    """
    conn, vectors, docs, nb = env
    (docs / "a.txt").write_text("radiant moray energy device", encoding="utf-8")
    sync(conn, nb, vectors)  # fake, dim=64로 최초 인덱싱

    new_vectors = VectorStore(tmp_path / "chroma", FakeEmbedder(dimension=128))

    # 그냥 index만 하면 설정 불일치로 막혀야 한다 (기존 동작, 회귀 확인)
    with pytest.raises(IndexConfigMismatch):
        sync(conn, nb, new_vectors)

    report = sync(conn, nb, new_vectors, reindex=True)

    assert report.new == 1
    assert _status(conn, "a.txt")[0] == "ok"
    assert _chunk_count(conn) == 1
    hits = new_vectors.query("radiant moray energy device", k=5)
    assert len(hits) == 1

    assert _config(conn, nb) == ("fake", 128, 800, 120)


# --- 실패 격리 --------------------------------------------------------------


class _ExplodingEmbedder(FakeEmbedder):
    """특정 본문에서만 터지는 임베더. 지문은 FakeEmbedder와 같게 유지한다."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        if any("EXPLODE" in text for text in texts):
            raise RuntimeError("임베딩 백엔드 실패")
        return super().embed(texts)


def test_embedding_failure_is_isolated_and_batch_continues(tmp_path):
    conn = connect(tmp_path / "notebook.db")
    vectors = VectorStore(tmp_path / "chroma", _ExplodingEmbedder())
    docs = tmp_path / "docs"
    docs.mkdir()
    nb = create_notebook(conn, "nb", [str(docs)])
    try:
        # 정렬 순서상 a가 먼저 처리된다. 예전에는 여기서 배치 전체가 죽었다.
        (docs / "a_boom.txt").write_text("EXPLODE now", encoding="utf-8")
        (docs / "b_good.txt").write_text("평범한 본문", encoding="utf-8")

        report = sync(conn, nb, vectors)

        assert report.failed == 1 and report.new == 1
        status, error = _status(conn, "a_boom.txt")
        assert status == "failed"
        assert "임베딩 백엔드 실패" in error
        assert _status(conn, "b_good.txt")[0] == "ok"
        # 실패한 소스의 청크는 남기지 않는다
        assert _chunk_count(conn) == 1
    finally:
        conn.close()


class _AlwaysExplodingEmbedder(FakeEmbedder):
    """모든 호출에서 터지는 임베더. 지문은 FakeEmbedder와 같게 유지한다."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("임베딩 백엔드 완전 실패")


def test_all_sources_failing_does_not_commit_a_false_fingerprint(tmp_path):
    """모든 소스가 실패한 실행은 지문을 남기면 안 된다.

    지문이 먼저 커밋되면, 이후 실행이 실제로는 아무것도 색인되지 않았는데도
    설정이 일치한다는 이유로 게이트를 조용히 통과해 "변경 없음"을 보고한다.
    """
    conn = connect(tmp_path / "notebook.db")
    vectors = VectorStore(tmp_path / "chroma", _AlwaysExplodingEmbedder())
    docs = tmp_path / "docs"
    docs.mkdir()
    nb = create_notebook(conn, "nb", [str(docs)])
    try:
        (docs / "a.txt").write_text("body", encoding="utf-8")

        report = sync(conn, nb, vectors)

        assert report.failed == 1 and report.new == 0
        assert _config(conn, nb) == (None, None, None, None)
    finally:
        conn.close()


def test_sqlite_failure_in_one_source_does_not_abort_the_batch(env):
    conn, vectors, docs, nb = env
    (docs / "a.txt").write_text("body", encoding="utf-8")
    (docs / "b.txt").write_text("body", encoding="utf-8")

    def flaky_extract(path):
        if path.name == "a.txt":
            raise ValueError("추출과 무관한 내부 오류")
        return extract(path)

    report = sync(conn, nb, vectors, extract_fn=flaky_extract)

    assert report.failed == 1 and report.new == 1
    assert _status(conn, "b.txt")[0] == "ok"


# --- 텍스트가 없는 소스 -----------------------------------------------------


def test_source_without_any_text_is_skipped_not_ok(env):
    conn, vectors, docs, nb = env
    (docs / "blank.txt").write_text("   \n\n  \t ", encoding="utf-8")

    report = sync(conn, nb, vectors)

    assert report.new == 0
    assert report.skipped == 1
    status, error = _status(conn, "blank.txt")
    assert status == "skipped"
    assert "텍스트가 없습니다" in error
    assert _chunk_count(conn) == 0


# --- 부분 추출 --------------------------------------------------------------


def test_partially_scanned_pdf_is_indexed_with_a_note(env, make_pdf, filler):
    conn, vectors, docs, nb = env
    partial = make_pdf("mixed.pdf", [filler, "", ""])
    partial.rename(docs / "mixed.pdf")

    report = sync(conn, nb, vectors)

    assert report.new == 1
    status, error = _status(conn, "mixed.pdf")
    assert status == "ok"
    assert error == "전체 3페이지 중 1페이지만 텍스트 추출됨"
    assert _chunk_count(conn) > 0


def test_fully_text_pdf_has_no_note(env, make_pdf, filler):
    conn, vectors, docs, nb = env
    full = make_pdf("full.pdf", [filler, filler])
    full.rename(docs / "full.pdf")

    sync(conn, nb, vectors)

    assert _status(conn, "full.pdf") == ("ok", None)
