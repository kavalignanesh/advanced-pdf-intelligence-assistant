
from app.reranker import Reranker


class FakeCrossEncoder:
    def predict(self, pairs):
        return [0.2, 0.9, 0.5]


def test_reranker_sorts_by_score():
    reranker = Reranker.__new__(Reranker)
    reranker.model = FakeCrossEncoder()

    documents = [
        {"text": "Document A", "page": 1},
        {"text": "Document B", "page": 2},
        {"text": "Document C", "page": 3}
    ]

    results = reranker.rerank(
        question="What is the answer?",
        documents=documents,
        top_k=3
    )

    assert results[0]["text"] == "Document B"
    assert results[1]["text"] == "Document C"
    assert results[2]["text"] == "Document A"


def test_reranker_returns_top_k():
    reranker = Reranker.__new__(Reranker)
    reranker.model = FakeCrossEncoder()

    documents = [
        {"text": "Document A", "page": 1},
        {"text": "Document B", "page": 2},
        {"text": "Document C", "page": 3}
    ]

    results = reranker.rerank(
        question="Test question",
        documents=documents,
        top_k=2
    )

    assert len(results) == 2


def test_reranker_handles_empty_documents():
    reranker = Reranker.__new__(Reranker)
    reranker.model = FakeCrossEncoder()

    results = reranker.rerank(
        question="Test question",
        documents=[]
    )

    assert results == []


def test_reranker_preserves_original_data():
    reranker = Reranker.__new__(Reranker)
    reranker.model = FakeCrossEncoder()

    documents = [
        {
            "text": "Python programming",
            "page": 1,
            "document_id": "doc1"
        },
        {
            "text": "Machine learning",
            "page": 2,
            "document_id": "doc2"
        },
        {
            "text": "Deep learning",
            "page": 3,
            "document_id": "doc3"
        }
    ]

    results = reranker.rerank(
        question="Explain Python",
        documents=documents
    )

    assert results[0]["document_id"] == "doc2"
    assert "rerank_score" in results[0]
