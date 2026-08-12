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
