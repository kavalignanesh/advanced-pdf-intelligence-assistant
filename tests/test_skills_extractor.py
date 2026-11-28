
import pytest

from app.skills_extractor import extract_skills, format_skills


def test_extract_programming_skills():
    text = "Python SQL Object-Oriented Programming (OOP)"

    result = extract_skills(text)

    assert "Programming" in result
    assert "Python" in result["Programming"]
    assert "SQL" in result["Programming"]


def test_extract_ai_ml_libraries():
    text = "NumPy Pandas TensorFlow PyTorch OpenCV"

    result = extract_skills(text)

    assert "AI/ML Libraries" in result
    assert "TensorFlow" in result["AI/ML Libraries"]
    assert "PyTorch" in result["AI/ML Libraries"]


def test_extract_generative_ai_skills():
    text = "LLMs Prompt Engineering Ollama LangChain"

    result = extract_skills(text)

    assert "Generative AI" in result
    assert "Ollama" in result["Generative AI"]
    assert "LangChain" in result["Generative AI"]


def test_rag_aliases_are_not_duplicated():
    text = (
        "RAG Retrieval-Augmented Generation (RAG) "
        "Retrieval Augmented Generation"
    )

    result = extract_skills(text)

    assert result["Generative AI"].count(
        "Retrieval-Augmented Generation (RAG)"
    ) == 1


def test_empty_text_returns_empty_dictionary():
    assert extract_skills("") == {}
    assert extract_skills("   ") == {}


def test_non_string_input_raises_error():
    with pytest.raises(TypeError):
        extract_skills(123)


def test_format_skills():
    extracted = {
        "Programming": ["Python", "SQL"]
    }

    result = format_skills(extracted)

    assert "**Programming**" in result
    assert "- Python" in result
    assert "- SQL" in result


def test_format_empty_skills():
    result = format_skills({})

    assert result == "No recognized technical skills were found."
