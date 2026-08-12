import math

from notebook_rag.indexing.embedder import Bge3Embedder, FakeEmbedder


def test_fake_embedder_is_deterministic():
    a = FakeEmbedder().embed(["moray device"])
    b = FakeEmbedder().embed(["moray device"])
    assert a == b


def test_fake_embedder_distinguishes_texts():
    vectors = FakeEmbedder().embed(["alpha", "beta"])
    assert vectors[0] != vectors[1]


def test_fake_embedder_respects_dimension():
    embedder = FakeEmbedder(dimension=16)
    assert embedder.dimension == 16
    assert len(embedder.embed(["x"])[0]) == 16


def test_fake_embedder_returns_unit_vectors():
    vector = FakeEmbedder().embed(["some text"])[0]
    assert math.isclose(math.sqrt(sum(v * v for v in vector)), 1.0, rel_tol=1e-9)


def test_fake_embedder_handles_empty_batch():
    assert FakeEmbedder().embed([]) == []


def test_fake_embedder_names_itself_fake():
    assert FakeEmbedder().name == "fake"


def test_bge3_embedder_name_is_its_model_name():
    """모델을 내려받지 않고도 지문에 쓸 이름을 알 수 있어야 한다."""
    assert Bge3Embedder().name == "BAAI/bge-m3"
    assert Bge3Embedder("other/model").name == "other/model"
    assert Bge3Embedder().dimension == 1024


class _RecordingModel:
    """encode 호출 크기를 기록하는 가짜 모델. sentence-transformers 불필요."""

    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def encode(self, texts, normalize_embeddings=True):
        self.batch_sizes.append(len(texts))
        return _Array([[float(len(t))] for t in texts])


class _Array(list):
    def tolist(self):
        return list(self)


def test_bge3_embedder_splits_large_inputs_into_batches():
    embedder = Bge3Embedder()
    model = _RecordingModel()
    embedder._model = model

    vectors = embedder.embed([f"t{i}" * (i + 1) for i in range(150)])

    assert model.batch_sizes == [64, 64, 22]
    assert len(vectors) == 150
    # 순서가 유지돼야 청크 id와 벡터가 어긋나지 않는다
    assert vectors == [[float(len(f"t{i}" * (i + 1)))] for i in range(150)]


def test_bge3_embedder_sends_small_input_in_one_call():
    embedder = Bge3Embedder()
    model = _RecordingModel()
    embedder._model = model

    embedder.embed(["a", "b", "c"])

    assert model.batch_sizes == [3]
