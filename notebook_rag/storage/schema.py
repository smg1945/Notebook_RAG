"""DDL. chunks_fts는 외부 콘텐츠 테이블이라 트리거로만 갱신된다."""

SCHEMA = """
CREATE TABLE IF NOT EXISTS notebooks (
    id            INTEGER PRIMARY KEY,
    name          TEXT NOT NULL UNIQUE,
    created_at    TEXT NOT NULL,
    -- 인덱스를 만든 설정의 지문. 전부 NULL이면 아직 인덱싱한 적이 없다.
    embedder_name TEXT,
    embedding_dim INTEGER,
    chunk_size    INTEGER,
    chunk_overlap INTEGER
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

# CREATE TABLE IF NOT EXISTS는 이미 있는 테이블을 손대지 않는다. 예전 스키마로
# 만들어진 DB가 조용히 컬럼 없이 돌지 않도록 여기서 명시적으로 덧붙인다.
ADDED_COLUMNS: dict[str, dict[str, str]] = {
    "notebooks": {
        "embedder_name": "TEXT",
        "embedding_dim": "INTEGER",
        "chunk_size": "INTEGER",
        "chunk_overlap": "INTEGER",
    },
}
