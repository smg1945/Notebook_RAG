from pathlib import Path

import chromadb

from notebook_rag.core.models import Chunk
from notebook_rag.indexing.embedder import Embedder


class VectorStore:
    """Chroma 래퍼. 임베딩은 우리가 계산해서 넘긴다.

    컬렉션 이름을 임베더 차원으로 네임스페이스한다. Chroma 컬렉션은 첫 삽입에서
    벡터 차원이 고정되고 레코드를 모두 지워도 리셋되지 않는다. 이름을 고정해두면
    --fake-embedder(64차원)로 채운 뒤 진짜 임베더(1024차원)로 재인덱싱할 때
    기존 컬렉션이 새 차원을 거부해 모든 소스가 실패한다. 차원별로 컬렉션을
    나누면 서로 다른 차원의 스토어가 같은 데이터 디렉터리를 공유해도 충돌하거나
    서로를 지우지 않는다. 버려진 실행의 벡터는 옛 컬렉션에 고아로 남을 뿐이며,
    다른 차원의 스토어는 그 컬렉션을 절대 열지 않으므로 조회되지 않는다.
    """

    def __init__(self, path: Path, embedder: Embedder) -> None:
        path.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(path))
        self._collection = client.get_or_create_collection(
            f"chunks_d{embedder.dimension}", metadata={"hnsw:space": "cosine"}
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
