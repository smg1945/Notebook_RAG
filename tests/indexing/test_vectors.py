import pytest

from notebook_rag.core.models import Chunk
from notebook_rag.indexing.embedder import FakeEmbedder
from notebook_rag.indexing.vectors import VectorStore


@pytest.fixture
def store(tmp_path):
    return VectorStore(tmp_path / "chroma", FakeEmbedder())


def _chunk(chunk_id: int, source_id: int, text: str) -> Chunk:
    return Chunk(
        id=chunk_id, source_id=source_id, ord=0, text=text, page_start=1, page_end=1
    )


def test_added_chunk_is_returned_by_query(store):
    store.add([_chunk(1, 10, "moray radiant energy device")])
    results = store.query("moray radiant energy device", k=5)
    assert [chunk_id for chunk_id, _ in results] == [1]


def test_delete_by_source_removes_only_that_source(store):
    store.add([_chunk(1, 10, "alpha text"), _chunk(2, 20, "beta text")])
    store.delete_by_source(10)
    remaining = {chunk_id for chunk_id, _ in store.query("text", k=10)}
    assert remaining == {2}


def test_delete_by_source_is_safe_when_nothing_matches(store):
    store.add([_chunk(1, 10, "alpha text")])
    store.delete_by_source(999)
    assert [chunk_id for chunk_id, _ in store.query("alpha text", k=5)] == [1]


def test_query_on_empty_store_returns_nothing(store):
    assert store.query("anything", k=5) == []


def test_add_rejects_chunk_without_id(store):
    with pytest.raises(ValueError, match="id"):
        store.add([_chunk(None, 10, "no id")])


def test_add_is_idempotent_for_same_id(store):
    store.add([_chunk(1, 10, "alpha")])
    store.add([_chunk(1, 10, "alpha revised")])
    assert len(store.query("alpha", k=10)) == 1
