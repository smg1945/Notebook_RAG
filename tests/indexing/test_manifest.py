from notebook_rag.indexing.manifest import (
    FileStat,
    SourceRow,
    detect_moves,
    diff_by_stat,
)


def _row(id_, path, sha="h", mtime=100.0, size=10):
    return SourceRow(id=id_, path=path, sha256=sha, mtime=mtime, size=size)


def test_unseen_file_is_added():
    diff = diff_by_stat([], [FileStat("a.pdf", 100.0, 10)])
    assert [f.path for f in diff.added] == ["a.pdf"]
    assert diff.changed == [] and diff.removed == [] and diff.unchanged == []


def test_identical_stat_is_unchanged():
    diff = diff_by_stat([_row(1, "a.pdf")], [FileStat("a.pdf", 100.0, 10)])
    assert [r.id for r in diff.unchanged] == [1]
    assert diff.changed == []


def test_new_mtime_marks_changed():
    diff = diff_by_stat([_row(1, "a.pdf")], [FileStat("a.pdf", 200.0, 10)])
    assert [(r.id, f.mtime) for r, f in diff.changed] == [(1, 200.0)]


def test_new_size_marks_changed():
    diff = diff_by_stat([_row(1, "a.pdf")], [FileStat("a.pdf", 100.0, 999)])
    assert [r.id for r, _ in diff.changed] == [1]


def test_null_mtime_always_marks_changed():
    """크래시로 매니페스트 커밋을 못 한 소스는 반드시 재처리된다."""
    row = SourceRow(id=1, path="a.pdf", sha256=None, mtime=None, size=None)
    diff = diff_by_stat([row], [FileStat("a.pdf", 100.0, 10)])
    assert [r.id for r, _ in diff.changed] == [1]


def test_missing_file_is_removed():
    diff = diff_by_stat([_row(1, "a.pdf")], [])
    assert [r.id for r in diff.removed] == [1]


def test_detect_moves_matches_by_hash():
    removed = [_row(1, "old/a.pdf", sha="deadbeef")]
    added = [FileStat("new/a.pdf", 100.0, 10)]
    moved, still_added, still_removed = detect_moves(
        added, removed, {"new/a.pdf": "deadbeef"}
    )
    assert [(r.id, f.path) for r, f in moved] == [(1, "new/a.pdf")]
    assert still_added == [] and still_removed == []


def test_detect_moves_leaves_unmatched_alone():
    removed = [_row(1, "old/a.pdf", sha="aaa")]
    added = [FileStat("new/b.pdf", 100.0, 10)]
    moved, still_added, still_removed = detect_moves(
        added, removed, {"new/b.pdf": "bbb"}
    )
    assert moved == []
    assert [f.path for f in still_added] == ["new/b.pdf"]
    assert [r.id for r in still_removed] == [1]


def test_detect_moves_pairs_each_removal_once():
    removed = [_row(1, "old/a.pdf", sha="same"), _row(2, "old/b.pdf", sha="same")]
    added = [FileStat("new/a.pdf", 100.0, 10)]
    moved, still_added, still_removed = detect_moves(
        added, removed, {"new/a.pdf": "same"}
    )
    assert len(moved) == 1
    assert still_added == []
    assert len(still_removed) == 1


def test_detect_moves_ignores_rows_without_hash():
    removed = [SourceRow(id=1, path="old/a.pdf", sha256=None, mtime=None, size=None)]
    added = [FileStat("new/a.pdf", 100.0, 10)]
    moved, still_added, still_removed = detect_moves(
        added, removed, {"new/a.pdf": "deadbeef"}
    )
    assert moved == []
    assert len(still_added) == 1 and len(still_removed) == 1
