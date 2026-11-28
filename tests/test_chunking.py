
import pytest

from app.chunking import create_chunks


def test_chunk_size_limit():
    pages = [{"page": 1, "text": "A" * 2000}]

    chunks = create_chunks(pages, chunk_size=800, overlap=150)

    assert all(len(chunk["text"]) <= 800 for chunk in chunks)


def test_chunk_overlap():
    pages = [{"page": 1, "text": "A" * 2000}]

    chunks = create_chunks(pages, chunk_size=800, overlap=150)

    for first, second in zip(chunks, chunks[1:]):
        assert first["text"][-150:] == second["text"][:150]


def test_short_text():
    pages = [{"page": 1, "text": "Short document"}]

    chunks = create_chunks(pages, chunk_size=800, overlap=150)

    assert len(chunks) == 1
    assert chunks[0]["text"] == "Short document"


def test_empty_pages():
    assert create_chunks([]) == []


def test_page_numbers_are_preserved():
    pages = [
        {"page": 1, "text": "First page content"},
        {"page": 2, "text": "Second page content"}
    ]

    chunks = create_chunks(pages)

    assert chunks[0]["page"] == 1
    assert chunks[1]["page"] == 2


def test_invalid_overlap():
    pages = [{"page": 1, "text": "Example content"}]

    with pytest.raises(ValueError):
        create_chunks(pages, chunk_size=100, overlap=100)
