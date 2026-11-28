
import re


PROJECT_TITLES = [
    # AI Resume
    "PDF Chatbot",
    "Local LLM Chatbot",
    "AI-Powered Image Classification and Prediction System",
    "API Data Processor",
    "Customer Churn Prediction",

    # Software Engineering Resume
    "Friends and Family Image Classification",
    "T20 World Cup Cricket Data Analytics",
    "Hybrid Image Denoising",
]

STOP_SECTIONS = [
    "Internship Experience",
    "Education",
    "Certifications & Professional Development",
]


def extract_project_section(text):
    """Extract the Projects section from flattened or line-based text."""

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    text = re.sub(r"\s+", " ", text).strip()

    projects_match = re.search(
        r"\bProjects\b",
        text,
        flags=re.IGNORECASE
    )

    if not projects_match:
        return ""

    remaining_text = text[projects_match.end():]

    stop_pattern = (
        r"\b(?:"
        + "|".join(
            re.escape(section)
            for section in STOP_SECTIONS
        )
        + r")\b"
    )

    stop_match = re.search(
        stop_pattern,
        remaining_text,
        flags=re.IGNORECASE
    )

    if stop_match:
        remaining_text = remaining_text[:stop_match.start()]

    return remaining_text.strip()


def extract_projects(text):
    """Extract recognized project titles and descriptions."""

    section_text = extract_project_section(text)

    if not section_text:
        return []

    title_positions = []

    for title in PROJECT_TITLES:
        pattern = (
            r"(?<!\w)"
            + re.escape(title)
            + r"(?=\s*[•●▪])"
        )

        for match in re.finditer(
            pattern,
            section_text,
            flags=re.IGNORECASE
        ):
            title_positions.append({
                "name": title,
                "start": match.start(),
                "end": match.end()
            })

    title_positions.sort(
        key=lambda item: item["start"]
    )

    projects = []

    for index, item in enumerate(title_positions):

        description_start = item["end"]

        if index + 1 < len(title_positions):
            description_end = title_positions[index + 1]["start"]
        else:
            description_end = len(section_text)

        description = section_text[
            description_start:description_end
        ].strip()

        description = re.sub(
            r"^[\s•●▪*-]+",
            "",
            description
        )

        if description:
            projects.append({
                "name": item["name"],
                "description": description
            })

    return projects
