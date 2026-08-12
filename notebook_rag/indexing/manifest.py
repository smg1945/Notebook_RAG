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
