
from app.hybrid_search import HybridSearch


def test_index_chunks():
    search = HybridSearch()
    chunks = [
        {"text": "Python programming language", "page": 1,
         "document_id": "doc1"},
        {"text": "Machine learning concepts", "page": 2,
         "document_id": "doc1"}
    ]

    search.index_chunks(chunks)

    assert len(search.chunks) == 2
    assert search.bm25 is not None


def test_hybrid_search_returns_results():
    search = HybridSearch()

    chunks = [
        {"text": "Python programming language", "page": 1,
         "document_id": "doc1"},
        {"text": "Machine learning concepts", "page": 2,
         "document_id": "doc1"}
    ]

    search.index_chunks(chunks)

    results = search.search(
        question="Python programming",
        vector_results=[],
        top_k=2
    )

    assert len(results) == 2
    assert results[0]["text"] == "Python programming language"
    assert "hybrid_score" in results[0]


def test_vector_and_keyword_results_are_combined():
    search = HybridSearch()

    chunks = [
        {"text": "Python programming language", "page": 1,
         "document_id": "doc1"},
        {"text": "Machine learning concepts", "page": 2,
         "document_id": "doc1"}
    ]

    search.index_chunks(chunks)

    vector_results = [
        {
            **chunks[1],
            "score": 0.95
        }
    ]

    results = search.search(
        question="Python",
        vector_results=vector_results,
        top_k=2
    )

    assert len(results) == 2
    assert any(
        result["text"] == "Machine learning concepts"
        for result in results
    )


def test_empty_chunks():
    search = HybridSearch()
    search.index_chunks([])

    results = search.search(
        question="Python",
        vector_results=[],
        top_k=5
    )

    assert results == []


def test_invalid_top_k():
    search = HybridSearch()
    search.index_chunks([])

    try:
        search.search("Python", [], top_k=0)
        assert False, "Expected ValueError"
    except ValueError:
        assert True
