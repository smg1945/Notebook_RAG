from pathlib import Path

import chromadb

from notebook_rag.core.models import Chunk
from notebook_rag.indexing.embedder import Embedder

_COLLECTION = "chunks"


class VectorStore:
    """Chroma 래퍼. 임베딩은 우리가 계산해서 넘긴다."""

    def __init__(self, path: Path, embedder: Embedder) -> None:
        path.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(path))
        self._collection = client.get_or_create_collection(
            _COLLECTION, metadata={"hnsw:space": "cosine"}
        )
        self.embedder = embedder  # sync가 인덱스 지문을 읽는 통로

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        for chunk in chunks:
            if chunk.id is None:
                raise ValueError("VectorStore.add에는 id가 채워진 Chunk가 필요합니다")
        self._collection.upsert(
            ids=[str(c.id) for c in chunks],
            embeddings=self.embedder.embed([c.text for c in chunks]),
            metadatas=[{"source_id": c.source_id} for c in chunks],
        )

    def delete_by_source(self, source_id: int) -> None:
        self._collection.delete(where={"source_id": source_id})

    def query(self, text: str, k: int) -> list[tuple[int, float]]:
        if self._collection.count() == 0:
            return []
        result = self._collection.query(
            query_embeddings=self.embedder.embed([text]),
            n_results=min(k, self._collection.count()),
        )
        return list(zip(
            (int(i) for i in result["ids"][0]),
            result["distances"][0],
        ))
