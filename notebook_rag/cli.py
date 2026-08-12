"""로컬 CLI. UI가 붙기 전까지 인덱싱을 확인하는 창구."""

import argparse
import sys
from pathlib import Path

from notebook_rag.indexing.embedder import Bge3Embedder, FakeEmbedder
from notebook_rag.indexing.sync import (
    IndexConfigMismatch,
    create_notebook,
    list_notebooks,
    sync,
)
from notebook_rag.indexing.vectors import VectorStore
from notebook_rag.storage.db import connect


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="notebook_rag")
    parser.add_argument("--data-dir", default="./data", help="DB와 벡터 저장 위치")
    parser.add_argument(
        "--fake-embedder",
        action="store_true",
        help="실제 모델 없이 배선만 확인 (검색 품질 없음)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    notebook = sub.add_parser("notebook", help="노트북 관리")
    notebook_sub = notebook.add_subparsers(dest="notebook_command", required=True)
    create = notebook_sub.add_parser("create", help="노트북 생성")
    create.add_argument("name")
    create.add_argument("folders", nargs="+")
    notebook_sub.add_parser("list", help="노트북 목록")

    index = sub.add_parser("index", help="노트북 인덱싱")
    index.add_argument("name")
    index.add_argument(
        "--reindex",
        action="store_true",
        help="기존 인덱스를 버리고 전체를 다시 인덱싱 (설정이 바뀌었을 때)",
    )
    return parser


def _print_problems(conn, notebook_id: int) -> None:
    rows = conn.execute(
        "SELECT path, status, error FROM sources"
        " WHERE notebook_id = ?"
        "   AND (status IN ('failed', 'skipped')"
        "        OR (status = 'ok' AND error IS NOT NULL))"
        " ORDER BY path",
        (notebook_id,),
    ).fetchall()
    problems = [r for r in rows if r["status"] != "ok"]
    partials = [r for r in rows if r["status"] == "ok"]

    if problems:
        print("\n처리하지 못한 파일:")
        for row in problems:
            print(f"  [{row['status']}] {Path(row['path']).name} — {row['error']}")
    if partials:
        # 인덱싱은 됐지만 일부만 들어간 파일. 조용히 넘어가면 안 된다.
        print("\n일부만 인덱싱된 파일:")
        for row in partials:
            print(f"  [부분] {Path(row['path']).name} — {row['error']}")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = _build_parser().parse_args(argv)
    data_dir = Path(args.data_dir)
    conn = connect(data_dir / "notebook.db")

    try:
        if args.command == "notebook":
            if args.notebook_command == "create":
                notebook_id = create_notebook(
                    conn, args.name, [str(Path(f).resolve()) for f in args.folders]
                )
                print(f"노트북 '{args.name}' 생성 (id={notebook_id})")
            else:
                for row in list_notebooks(conn):
                    print(f"{row['id']}\t{row['name']}")
            return 0

        row = conn.execute(
            "SELECT id FROM notebooks WHERE name = ?", (args.name,)
        ).fetchone()
        if row is None:
            print(f"노트북 '{args.name}'을 찾을 수 없습니다")
            return 1

        embedder = FakeEmbedder() if args.fake_embedder else Bge3Embedder()
        vectors = VectorStore(data_dir / "chroma", embedder)
        try:
            report = sync(conn, row["id"], vectors, reindex=args.reindex)
        except IndexConfigMismatch as exc:
            print(str(exc))
            print("전체 재인덱싱하려면 --reindex를 붙이세요")
            return 1
        print(report.summary_line())
        _print_problems(conn, row["id"])
        return 0
    finally:
        conn.close()
