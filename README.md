# Notebook_RAG

노트북 단위로 개인 자료를 모아 질의하는 로컬 RAG 시스템 (NotebookLM 방식).
모든 처리가 로컬에서 이루어지며, 외부 API 없이 동작합니다.

## 구조

```
notebook_rag/
├── ingest/     # PDF(PyMuPDF) · DOCX(python-docx) · 플레인텍스트 파서
├── core/       # 청킹 · 도메인 모델
├── indexing/   # 스캐너 → 임베딩(sentence-transformers) → 벡터 인덱싱(ChromaDB) · 증분 동기화(manifest)
├── storage/    # SQLite 메타데이터 저장소
└── cli.py      # CLI 엔트리포인트
```

## 사용법

```bash
pip install -e ".[embeddings]"

python -m notebook_rag notebook create <이름>   # 노트북 생성
python -m notebook_rag notebook list            # 노트북 목록
python -m notebook_rag index <이름> <자료폴더>   # 노트북 인덱싱 (--reindex: 전체 재인덱싱)
```

`--data-dir`로 DB·벡터 저장 위치를 지정할 수 있습니다 (기본 `./data`).

## 테스트

```bash
pip install -e ".[dev]"
pytest            # 기능 테스트 (110개)
pytest -m eval    # 실제 임베딩 모델이 필요한 검색 품질 평가
```

검색 품질 평가(`eval` 마커)는 기능 테스트와 분리되어 있어, 기본 실행은 모델 다운로드 없이 빠르게 돕니다.

## 로드맵

- [x] 계획 1 — 인제스트 → 청킹 → 임베딩 → 인덱싱 파이프라인 (증분 재인덱싱 포함)
- [ ] 계획 2 — 검색·질의 인터페이스
- [ ] 계획 3 — 답변 생성(로컬 LLM 연동)
- [ ] 계획 4 — UI
