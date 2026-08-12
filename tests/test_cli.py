import io
import sys

from notebook_rag.cli import main


def test_create_and_list_notebook(tmp_path, capsys):
    docs = tmp_path / "docs"
    docs.mkdir()
    data = str(tmp_path / "data")

    assert main(["--data-dir", data, "notebook", "create", "rex", str(docs)]) == 0
    assert "rex" in capsys.readouterr().out

    assert main(["--data-dir", data, "notebook", "list"]) == 0
    assert "1\trex" in capsys.readouterr().out


def test_index_reports_summary(tmp_path, capsys):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("radiant energy device", encoding="utf-8")
    data = str(tmp_path / "data")
    main(["--data-dir", data, "notebook", "create", "rex", str(docs)])

    exit_code = main(["--data-dir", data, "--fake-embedder", "index", "rex"])

    assert exit_code == 0
    assert "신규 1" in capsys.readouterr().out


def test_index_lists_problem_sources(tmp_path, capsys):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "bad.hwp").write_bytes(b"\x00")
    data = str(tmp_path / "data")
    main(["--data-dir", data, "notebook", "create", "rex", str(docs)])

    main(["--data-dir", data, "--fake-embedder", "index", "rex"])

    out = capsys.readouterr().out
    assert "bad.hwp" in out
    assert "지원하지 않는 형식" in out


def test_real_embedder_refuses_to_reuse_a_fake_index(tmp_path, capsys):
    """--fake-embedder로 만든 인덱스를 진짜 임베더가 '변경 없음'으로 넘기면 안 된다."""
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("radiant energy device", encoding="utf-8")
    data = str(tmp_path / "data")
    main(["--data-dir", data, "notebook", "create", "rex", str(docs)])
    main(["--data-dir", data, "--fake-embedder", "index", "rex"])
    capsys.readouterr()

    # 진짜 임베더 경로. 설정 검사가 먼저라 모델을 내려받지 않는다.
    exit_code = main(["--data-dir", data, "index", "rex"])

    out = capsys.readouterr().out
    assert exit_code == 1
    assert "인덱스 설정이 다릅니다" in out
    assert "--reindex" in out
    assert "변경 없음" not in out


def test_reindex_flag_reprocesses_everything(tmp_path, capsys):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("radiant energy device", encoding="utf-8")
    data = str(tmp_path / "data")
    main(["--data-dir", data, "notebook", "create", "rex", str(docs)])
    main(["--data-dir", data, "--fake-embedder", "index", "rex"])
    capsys.readouterr()

    assert main(["--data-dir", data, "--fake-embedder", "index", "rex"]) == 0
    assert "변경 없음" in capsys.readouterr().out

    exit_code = main(["--data-dir", data, "--fake-embedder", "index", "rex", "--reindex"])

    assert exit_code == 0
    assert "신규 1" in capsys.readouterr().out


def test_index_lists_partially_extracted_sources(tmp_path, capsys, make_pdf, filler):
    docs = tmp_path / "docs"
    docs.mkdir()
    make_pdf("mixed.pdf", [filler, "", ""]).rename(docs / "mixed.pdf")
    data = str(tmp_path / "data")
    main(["--data-dir", data, "notebook", "create", "rex", str(docs)])

    main(["--data-dir", data, "--fake-embedder", "index", "rex"])

    out = capsys.readouterr().out
    assert "일부만 인덱싱된 파일" in out
    assert "mixed.pdf" in out
    assert "전체 3페이지 중 1페이지만 텍스트 추출됨" in out


def test_index_unknown_notebook_returns_error(tmp_path, capsys):
    data = str(tmp_path / "data")
    assert main(["--data-dir", data, "--fake-embedder", "index", "nope"]) == 1
    assert "찾을 수 없습니다" in capsys.readouterr().out


def test_index_output_survives_cp949_console(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "bad.hwp").write_bytes(b"\x00")
    data = str(tmp_path / "data")
    main(["--data-dir", data, "notebook", "create", "rex", str(docs)])

    buffer = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(buffer, encoding="cp949"))
    exit_code = main(["--data-dir", data, "--fake-embedder", "index", "rex"])
    sys.stdout.flush()

    assert exit_code == 0
    assert "bad.hwp" in buffer.getvalue().decode("utf-8")
