import math

from notebook_rag.indexing.embedder import FakeEmbedder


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
