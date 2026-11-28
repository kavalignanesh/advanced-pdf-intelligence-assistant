
import re


SKILL_CATEGORIES = {
    "Programming": [
        "Python",
        "SQL",
        "Object-Oriented Programming (OOP)",
        "Data Structures and Algorithms",
    ],
    "Generative AI": [
        "Large Language Models (LLMs)",
        "Retrieval-Augmented Generation (RAG)",
        "Prompt Engineering",
        "Ollama",
        "LangChain",
        "Llama 3.2",
    ],
    "Software Development": [
        "Git",
        "GitHub",
        "FastAPI",
        "REST APIs",
        "Streamlit",
        "Exception Handling",
        "Debugging",
    ],
    "AI/ML Libraries": [
        "NumPy",
        "Pandas",
        "Scikit-learn",
        "TensorFlow",
        "PyTorch",
        "OpenCV",
        "ChromaDB",
        "Sentence Transformers",
    ],
}


SKILL_ALIASES = {
    "Retrieval-Augmented Generation (RAG)": [
        "Retrieval-Augmented Generation (RAG)",
        "Retrieval Augmented Generation",
        "RAG",
    ]
}


def contains_skill(text, skill):
    """Check for a case-insensitive whole-term match."""
    pattern = r"(?<!\w)" + re.escape(skill) + r"(?!\w)"
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def extract_skills(text):
    """Extract recognized skills and group them by category."""
    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    if not text.strip():
        return {}

    extracted = {}

    for category, skills in SKILL_CATEGORIES.items():
        matched_skills = []

        for skill in skills:
            aliases = SKILL_ALIASES.get(skill, [skill])

            if any(contains_skill(text, alias) for alias in aliases):
                matched_skills.append(skill)

        if matched_skills:
            extracted[category] = matched_skills

    return extracted


def format_skills(extracted):
    """Format extracted skills as readable Markdown."""
    if not extracted:
        return "No recognized technical skills were found."

    sections = []

    for category, skills in extracted.items():
        sections.append(
            f"**{category}**\n"
            + "\n".join(f"- {skill}" for skill in skills)
        )

    return "\n\n".join(sections)
