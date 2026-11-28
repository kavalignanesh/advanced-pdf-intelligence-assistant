
from app.rag_pipeline import RAGPipeline


def test_technical_skills_ranked_first():
    sources = [
        {
            "text": "Professional Summary Python SQL",
            "score": 0.44
        },
        {
            "text": "Technical Skills Python SQL NumPy Pandas",
            "score": 0.35
        }
    ]

    results = RAGPipeline._rank_skill_sources(sources)

    assert results[0]["section_type"] == "Technical Skills"


def test_professional_summary_ranked_second():
    sources = [
        {
            "text": "Technical Skills Python SQL",
            "score": 0.35
        },
        {
            "text": "Professional Summary Python SQL",
            "score": 0.44
        },
        {
            "text": "Projects Python Streamlit",
            "score": 0.23
        }
    ]

    results = RAGPipeline._rank_skill_sources(sources)

    assert results[1]["section_type"] == "Professional Summary"


def test_projects_ranked_third():
    sources = [
        {
            "text": "Technical Skills Python SQL",
            "score": 0.35
        },
        {
            "text": "Professional Summary Python SQL",
            "score": 0.44
        },
        {
            "text": "Projects Python Streamlit Ollama",
            "score": 0.23
        }
    ]

    results = RAGPipeline._rank_skill_sources(sources)

    assert results[2]["section_type"] == "Projects / Experience"


def test_sources_without_skills_are_excluded():
    sources = [
        {
            "text": "Certifications and educational qualifications",
            "score": 0.50
        },
        {
            "text": "Technical Skills Python SQL",
            "score": 0.35
        }
    ]

    results = RAGPipeline._rank_skill_sources(sources)

    assert len(results) == 1
    assert results[0]["section_type"] == "Technical Skills"


def test_only_top_three_sources_returned():
    sources = [
        {"text": "Technical Skills Python SQL", "score": 0.5},
        {"text": "Professional Summary Python", "score": 0.4},
        {"text": "Projects Python Streamlit", "score": 0.3},
        {"text": "Work Experience Python SQL", "score": 0.2}
    ]

    results = RAGPipeline._rank_skill_sources(
        sources,
        top_n=3
    )

    assert len(results) == 3


def test_relevance_score_is_calculated():
    sources = [
        {
            "text": "Technical Skills Python SQL NumPy",
            "score": 0.35
        }
    ]

    results = RAGPipeline._rank_skill_sources(sources)

    assert results[0]["matched_skill_count"] == 3
    assert results[0]["relevance_score"] == 103
