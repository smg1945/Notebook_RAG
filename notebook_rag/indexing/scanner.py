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
