"""임베더 추상화. 테스트는 FakeEmbedder로 돌아 모델 다운로드가 필요 없다."""

import hashlib
import math
from typing import Protocol


class Embedder(Protocol):
    name: str
    dimension: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class FakeEmbedder:
    """텍스트 해시로 결정적 단위벡터를 만든다. 테스트 전용."""

    name = "fake"

    def __init__(self, dimension: int = 64) -> None:
        self.dimension = dimension

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            raw = hashlib.shake_256(text.encode("utf-8")).digest(self.dimension * 4)
            vector = [
                int.from_bytes(raw[i * 4 : (i + 1) * 4], "big") / 2**32 - 0.5
                for i in range(self.dimension)
            ]
            norm = math.sqrt(sum(v * v for v in vector)) or 1.0
            vectors.append([v / norm for v in vector])
        return vectors


class Bge3Embedder:
    """BGE-m3 로컬 임베더. 다국어라 한국어 자료도 처리한다."""

    dimension = 1024
    # 큰 PDF 하나가 수만 청크가 될 수 있어 한 번에 넘기지 않는다.
    batch_size = 64

    def __init__(self, model_name: str = "BAAI/bge-m3") -> None:
        self.name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.name)
        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            vectors.extend(model.encode(batch, normalize_embeddings=True).tolist())
        return vectors
