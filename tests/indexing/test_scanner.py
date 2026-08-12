import hashlib
from pathlib import Path

from notebook_rag.indexing.scanner import hash_file, scan_folders


def test_scan_includes_only_document_extensions(tmp_path):
    (tmp_path / "a.pdf").write_bytes(b"x")
    (tmp_path / "b.txt").write_text("x")
    (tmp_path / "c.hwp").write_bytes(b"x")
    (tmp_path / "d.gif").write_bytes(b"x")
    (tmp_path / "e.zip").write_bytes(b"x")

    names = {Path(s.path).name for s in scan_folders([str(tmp_path)])}
    assert names == {"a.pdf", "b.txt", "c.hwp"}


def test_scan_recurses_into_subfolders(tmp_path):
    nested = tmp_path / "sub" / "deep"
    nested.mkdir(parents=True)
    (nested / "a.pdf").write_bytes(b"x")
    assert len(scan_folders([str(tmp_path)])) == 1


def test_scan_reports_mtime_and_size(tmp_path):
    target = tmp_path / "a.txt"
    target.write_text("hello")
    stat = scan_folders([str(tmp_path)])[0]
    assert stat.size == 5
    assert stat.mtime == target.stat().st_mtime


def test_scan_skips_missing_folder(tmp_path):
    assert scan_folders([str(tmp_path / "nope")]) == []


def test_scan_deduplicates_overlapping_folders(tmp_path):
    (tmp_path / "a.pdf").write_bytes(b"x")
    results = scan_folders([str(tmp_path), str(tmp_path)])
    assert len(results) == 1


def test_scan_result_is_sorted(tmp_path):
    for name in ("c.txt", "a.txt", "b.txt"):
        (tmp_path / name).write_text("x")
    paths = [s.path for s in scan_folders([str(tmp_path)])]
    assert paths == sorted(paths)


def test_hash_file_matches_hashlib(tmp_path):
    target = tmp_path / "a.bin"
    payload = b"radiant energy" * 1000
    target.write_bytes(payload)
    assert hash_file(str(target)) == hashlib.sha256(payload).hexdigest()
