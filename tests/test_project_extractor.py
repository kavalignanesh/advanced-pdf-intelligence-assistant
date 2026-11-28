
from app.project_extractor import (
    extract_project_section,
    extract_projects
)


def test_extract_project_section():
    text = """
Professional Summary
Python developer.

Projects
PDF Chatbot
• Developed a local RAG application using Python and Ollama.
• Used ChromaDB for vector storage.

Local LLM Chatbot
• Built a conversational AI application using Streamlit.

Internship Experience
Data Analytics Intern
• Performed data analysis.
"""

    result = extract_project_section(text)

    assert "PDF Chatbot" in result
    assert "Local LLM Chatbot" in result
    assert "Data Analytics Intern" not in result


def test_extract_projects():
    text = """
Professional Summary
Python developer.

Projects
PDF Chatbot
• Developed a local RAG application using Python and Ollama.

Local LLM Chatbot
• Built a conversational AI application using Streamlit.

Education
B.Tech
"""

    projects = extract_projects(text)

    assert len(projects) == 2
    assert projects[0]["name"] == "PDF Chatbot"
    assert projects[1]["name"] == "Local LLM Chatbot"


def test_no_projects():
    text = """
Professional Summary
Python developer.

Education
B.Tech
"""

    assert extract_projects(text) == []
