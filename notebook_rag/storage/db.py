import sqlite3
from pathlib import Path

from notebook_rag.storage.schema import ADDED_COLUMNS, SCHEMA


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


def _add_missing_columns(conn: sqlite3.Connection) -> None:
    """예전 스키마로 만들어진 DB에 나중에 생긴 컬럼을 덧붙인다. 멱등하다."""
    for table, columns in ADDED_COLUMNS.items():
        existing = {
            row["name"] for row in conn.execute(f"PRAGMA table_info({table})")
        }
        for column, column_type in columns.items():
            if column not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {column_type}")


def connect(path: Path | str) -> sqlite3.Connection:
    """스키마를 보장하고 커넥션을 돌려준다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    _assert_fts5(conn)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    _add_missing_columns(conn)
    conn.commit()
    return conn
