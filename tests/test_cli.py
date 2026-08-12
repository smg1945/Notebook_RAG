from notebook_rag.cli import main


def test_create_and_list_notebook(tmp_path, capsys):
    docs = tmp_path / "docs"
    docs.mkdir()
    data = str(tmp_path / "data")

    assert main(["--data-dir", data, "notebook", "create", "rex", str(docs)]) == 0
    assert main(["--data-dir", data, "notebook", "list"]) == 0

    assert "rex" in capsys.readouterr().out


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


def test_index_unknown_notebook_returns_error(tmp_path, capsys):
    data = str(tmp_path / "data")
    assert main(["--data-dir", data, "--fake-embedder", "index", "nope"]) == 1
    assert "찾을 수 없습니다" in capsys.readouterr().out
