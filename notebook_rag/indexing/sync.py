"""인덱싱 오케스트레이션. 소스 단위 멱등 갱신과 실패 격리를 책임진다."""

import contextlib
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
from notebook_rag.ingest.base import ScannedDocument

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 120

_CONFIG_COLUMNS = ("embedder_name", "embedding_dim", "chunk_size", "chunk_overlap")


class IndexConfigMismatch(RuntimeError):
    """현재 설정이 기존 인덱스를 만든 설정과 다르다.

    그대로 진행하면 차원도 의미도 다른 벡터가 한 컬렉션에 섞여
    검색이 조용히 망가진다. 그래서 진행하지 않고 멈춘다.
    """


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
    chunk_size: int,
    chunk_overlap: int,
) -> SourceStatus:
    source_id = _ensure_source(conn, notebook_id, stat.path)
    _purge_chunks(conn, vectors, source_id)

    try:
        doc = extract_fn(Path(stat.path))
        chunks = chunk_document(
            doc.text,
            doc.page_starts,
            source_id=source_id,
            size=chunk_size,
            overlap=chunk_overlap,
        )
        if not chunks:
            # 청크가 0개면 벡터도 0개다. ok로 세면 인덱싱된 척하는 빈 소스가 된다.
            _commit_manifest(
                conn, source_id, stat, sha,
                SourceStatus.SKIPPED, "추출된 텍스트가 없습니다",
            )
            return SourceStatus.SKIPPED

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
    except Exception as exc:
        # 추출뿐 아니라 임베딩·Chroma·sqlite 실패도 이 소스 하나로 가둔다.
        # KeyboardInterrupt/SystemExit는 BaseException이라 여기 걸리지 않고
        # 그대로 전파된다 — 크래시 복구 경로가 이에 의존한다.
        status = (
            SourceStatus.SKIPPED
            if isinstance(exc, ScannedDocument)
            else SourceStatus.FAILED
        )
        # 중간까지 들어간 청크/벡터는 남기지 않는다
        with contextlib.suppress(Exception):
            _purge_chunks(conn, vectors, source_id)
        # 실패해도 stat을 기록해 매 실행마다 재시도하지 않는다
        _commit_manifest(conn, source_id, stat, sha, status, str(exc))
        return status

    note = None
    if doc.is_partial:
        note = (
            f"전체 {doc.page_count}페이지 중"
            f" {doc.text_page_count}페이지만 텍스트 추출됨"
        )
    _commit_manifest(conn, source_id, stat, sha, SourceStatus.OK, note)
    return SourceStatus.OK


def _describe_config(config: tuple) -> str:
    return (
        f"임베더={config[0]}, 차원={config[1]},"
        f" 청크={config[2]}/{config[3]}"
    )


def _check_config_gate(
    conn: sqlite3.Connection,
    notebook_id: int,
    config: tuple,
    reindex: bool,
) -> None:
    """인덱스를 만든 설정과 현재 설정이 같은지 확인만 한다. 쓰지는 않는다.

    쓰기는 sync() 끝에서 실제로 작업이 성공한 뒤에만 일어난다 (아래
    _commit_config 참고) — 여기서 미리 기록하면, 예를 들어 --reindex 뒤
    모든 소스가 실패해도 DB는 한 번도 달성한 적 없는 설정을 달성했다고
    주장하게 되고, 다음 실행은 그 거짓 지문과 설정이 일치한다는 이유로
    게이트를 조용히 통과해 "변경 없음"을 보고한다.

    한 번도 인덱싱하지 않았거나 --reindex면 통과시킨다. --reindex는 이번
    실행에서 기존 소스를 모두 지우고 다시 채우는 중이므로, 아직 반영되지
    않은 옛 지문과 비교해 막으면 안 된다.
    """
    row = conn.execute(
        f"SELECT {', '.join(_CONFIG_COLUMNS)} FROM notebooks WHERE id = ?",
        (notebook_id,),
    ).fetchone()
    # 없는 노트북이면 예전처럼 조용히 아무것도 하지 않는다
    stored = tuple(row[column] for column in _CONFIG_COLUMNS) if row else (None,) * 4

    if reindex or all(value is None for value in stored):
        return

    if stored != config:
        raise IndexConfigMismatch(
            f"인덱스 설정이 다릅니다. 저장됨: {_describe_config(stored)}"
            f" / 현재: {_describe_config(config)}"
        )


def _commit_config(conn: sqlite3.Connection, notebook_id: int, config: tuple) -> None:
    conn.execute(
        "UPDATE notebooks SET embedder_name = ?, embedding_dim = ?,"
        " chunk_size = ?, chunk_overlap = ? WHERE id = ?",
        (*config, notebook_id),
    )
    conn.commit()


def _drop_all_sources(
    conn: sqlite3.Connection, notebook_id: int, vectors: VectorStore
) -> None:
    """전체 재인덱싱. 소스 행과 벡터를 지워 평소 경로가 모두 신규로 보게 만든다."""
    for row in _source_rows(conn, notebook_id):
        vectors.delete_by_source(row.id)
    conn.execute("DELETE FROM sources WHERE notebook_id = ?", (notebook_id,))
    conn.commit()


def sync(
    conn: sqlite3.Connection,
    notebook_id: int,
    vectors: VectorStore,
    extract_fn=extract,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    reindex: bool = False,
) -> SyncReport:
    config = (
        vectors.embedder.name,
        vectors.embedder.dimension,
        chunk_size,
        chunk_overlap,
    )
    _check_config_gate(conn, notebook_id, config, reindex)
    if reindex:
        _drop_all_sources(conn, notebook_id, vectors)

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
        status = _index_source(
            conn, vectors, notebook_id, stat, sha, extract_fn,
            chunk_size, chunk_overlap,
        )
        if status is SourceStatus.OK:
            if is_new:
                report.new += 1
            else:
                report.updated += 1
        elif status is SourceStatus.SKIPPED:
            report.skipped += 1
        else:
            report.failed += 1

    # 이번 실행에서 시도한 소스가 있는데 전부 실패했다면 지문을 남기지 않는다.
    # 아무것도 이 설정으로 달성되지 않았으니, DB가 달성했다고 주장하면 안 된다.
    attempted = len(work)
    all_attempts_failed = attempted > 0 and report.failed == attempted
    if not all_attempts_failed:
        _commit_config(conn, notebook_id, config)

    return report
