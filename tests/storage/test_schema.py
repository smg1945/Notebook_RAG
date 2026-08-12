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
