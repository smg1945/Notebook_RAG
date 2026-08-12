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
