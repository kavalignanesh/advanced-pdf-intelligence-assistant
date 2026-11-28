
from app.context_builder import build_context


def test_build_context_with_document_name():
    results = [
        {
            "document_id": "doc_1",
            "page": 5,
            "text": "Machine learning is a branch of AI."
        }
    ]

    context = build_context(
        results,
        {"doc_1": "machine_learning.pdf"}
    )

    assert "machine_learning.pdf" in context
    assert "Page 5" in context
    assert "Machine learning is a branch of AI." in context


def test_build_context_with_multiple_documents():
    results = [
        {
            "document_id": "doc_1",
            "page": 2,
            "text": "Document one content."
        },
        {
            "document_id": "doc_2",
            "page": 7,
            "text": "Document two content."
        }
    ]

    context = build_context(
        results,
        {
            "doc_1": "first.pdf",
            "doc_2": "second.pdf"
        }
    )

    assert "first.pdf" in context
    assert "second.pdf" in context
    assert "Page 2" in context
    assert "Page 7" in context


def test_empty_results():
    assert build_context([]) == ""
