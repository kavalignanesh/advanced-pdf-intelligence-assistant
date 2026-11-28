
import pytest
import chromadb

from app.vector_store import VectorStore


@pytest.fixture
def vector_store(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "app.vector_store.VECTOR_DB_DIR",
        tmp_path / "test_chroma_db"
    )

    return VectorStore()


@pytest.fixture
def sample_data():
    chunks = [
        {"text": "Python programming basics", "page": 1},
        {"text": "Machine learning introduction", "page": 2}
    ]

    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0]
    ]

    return chunks, embeddings


def test_add_documents(vector_store, sample_data):
    chunks, embeddings = sample_data

    vector_store.add_documents(
        chunks, embeddings, "doc1", "python.pdf"
    )

    assert vector_store.collection.count() == 2


def test_search_returns_results(vector_store, sample_data):
    chunks, embeddings = sample_data

    vector_store.add_documents(
        chunks, embeddings, "doc1", "python.pdf"
    )

    results = vector_store.search(
        query_embedding=[1.0, 0.0, 0.0],
        top_k=2
    )

    assert len(results) == 2
    assert results[0]["text"] == "Python programming basics"
    assert results[0]["filename"] == "python.pdf"


def test_search_filters_documents(vector_store):
    vector_store.add_documents(
        [{"text": "Python programming", "page": 1}],
        [[1.0, 0.0, 0.0]],
        "doc1",
        "python.pdf"
    )

    vector_store.add_documents(
        [{"text": "Machine learning", "page": 1}],
        [[0.0, 1.0, 0.0]],
        "doc2",
        "ml.pdf"
    )

    results = vector_store.search(
        query_embedding=[1.0, 0.0, 0.0],
        top_k=5,
        document_ids=["doc1"]
    )

    assert len(results) == 1
    assert results[0]["document_id"] == "doc1"


def test_empty_document_selection(vector_store):
    results = vector_store.search(
        query_embedding=[1.0, 0.0, 0.0],
        document_ids=["missing"]
    )

    assert results == []


def test_get_document_chunks(vector_store, sample_data):
    chunks, embeddings = sample_data

    vector_store.add_documents(
        chunks, embeddings, "doc1", "python.pdf"
    )

    results = vector_store.get_document_chunks(["doc1"])

    assert len(results) == 2
    assert results[0]["document_id"] == "doc1"


def test_list_documents(vector_store, sample_data):
    chunks, embeddings = sample_data

    vector_store.add_documents(
        chunks, embeddings, "doc1", "python.pdf"
    )

    documents = vector_store.list_documents()

    assert len(documents) == 1
    assert documents[0]["filename"] == "python.pdf"
    assert documents[0]["chunks"] == 2


def test_invalid_embedding_count(vector_store):
    chunks = [
        {"text": "Python programming", "page": 1}
    ]

    with pytest.raises(ValueError, match="must match"):
        vector_store.add_documents(
            chunks,
            [],
            "doc1",
            "python.pdf"
        )
