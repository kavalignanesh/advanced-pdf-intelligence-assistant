
import hashlib

from app.chunking import create_chunks
from app.config import TOP_K, RERANK_TOP_K, CHUNK_OVERLAP
from app.context_builder import build_context
from app.document_processor import extract_text_from_pdf
from app.embeddings import EmbeddingService
from app.hybrid_search import HybridSearch
from app.llm import LLMService
from app.project_extractor import extract_projects
from app.reranker import Reranker
from app.skills_extractor import extract_skills, format_skills
from app.vector_store import VectorStore


class RAGPipeline:

    def __init__(self):
        self.embedding_service = EmbeddingService()
        self.vector_store = VectorStore()
        self.reranker = Reranker()
        self.hybrid_search = HybridSearch()
        self.llm_service = LLMService()

    def process_pdf(self, pdf_bytes, filename):
        document_id = hashlib.sha256(pdf_bytes).hexdigest()

        pages = extract_text_from_pdf(pdf_bytes)
        chunks = create_chunks(pages)

        if not chunks:
            raise ValueError("No usable text found in this PDF.")

        embeddings = self.embedding_service.embed_documents(
            [chunk["text"] for chunk in chunks]
        )

        self.vector_store.add_documents(
            chunks=chunks,
            embeddings=embeddings,
            document_id=document_id,
            filename=filename
        )

        return {
            "document_id": document_id,
            "filename": filename,
            "pages": len(pages),
            "chunks": len(chunks)
        }

    def list_documents(self):
        return self.vector_store.list_documents()

    @staticmethod
    def _is_project_question(question):
        question = question.lower()

        project_keywords = [
            "project",
            "projects",
            "project details",
            "project description",
            "purpose of the project",
            "technologies used in the project"
        ]

        return any(
            keyword in question
            for keyword in project_keywords
        )

    @staticmethod
    def _is_skill_question(question):
        question = question.lower().strip()

        project_keywords = [
            "project",
            "projects",
            "internship",
            "internships",
            "work experience",
            "professional experience",
            "responsibilities",
            "developed",
            "implemented",
            "built",
            "purpose",
            "architecture"
        ]

        if any(
            keyword in question
            for keyword in project_keywords
        ):
            return False

        skill_keywords = [
            "skill",
            "skills",
            "programming language",
            "programming languages",
            "coding language",
            "technical skill",
            "technical skills",
            "framework",
            "frameworks",
            "library",
            "libraries",
            "tech stack",
            "technical stack",
            "generative ai category",
            "ai and machine learning libraries"
        ]

        return any(
            keyword in question
            for keyword in skill_keywords
        )

    @staticmethod
    def _select_skill_categories(question, extracted_skills):
        question = question.lower()

        category_keywords = {
            "Programming": [
                "programming",
                "programming language",
                "coding language"
            ],
            "Generative AI": [
                "generative ai",
                "genai",
                "llm",
                "large language model",
                "rag",
                "prompt engineering"
            ],
            "Software Development": [
                "software development",
                "development tools",
                "version control",
                "debugging",
                "exception handling"
            ],
            "AI/ML Libraries": [
                "ai/ml",
                "ai and machine learning",
                "machine learning libraries",
                "ml libraries",
                "ai libraries",
                "deep learning libraries"
            ]
        }

        all_skill_phrases = [
            "all skills",
            "all technical skills",
            "complete skills",
            "entire technical stack"
        ]

        if any(
            phrase in question
            for phrase in all_skill_phrases
        ):
            return extracted_skills

        selected_categories = []

        for category, keywords in category_keywords.items():
            if any(
                keyword in question
                for keyword in keywords
            ):
                selected_categories.append(category)

        if selected_categories:
            return {
                category: extracted_skills[category]
                for category in selected_categories
                if category in extracted_skills
            }

        return extracted_skills

    @staticmethod
    def _rank_skill_sources(sources, top_n=3):
        ranked_sources = []

        for source in sources:
            text = source.get("text", "")
            lowered_text = text.lower()

            extracted = extract_skills(text)

            skill_count = sum(
                len(skills)
                for skills in extracted.values()
            )

            if "technical skills" in lowered_text:
                section_bonus = 100
                section_type = "Technical Skills"

            elif "professional summary" in lowered_text:
                section_bonus = 60
                section_type = "Professional Summary"

            elif any(
                keyword in lowered_text
                for keyword in [
                    "projects",
                    "internship experience",
                    "work experience"
                ]
            ):
                section_bonus = 30
                section_type = "Projects / Experience"

            else:
                section_bonus = 0
                section_type = "General Content"

            relevance_score = section_bonus + skill_count

            if skill_count == 0:
                continue

            ranked_sources.append({
                **source,
                "relevance_score": relevance_score,
                "matched_skill_count": skill_count,
                "section_type": section_type
            })

        ranked_sources.sort(
            key=lambda item: (
                item["relevance_score"],
                item.get("score", 0)
            ),
            reverse=True
        )

        return ranked_sources[:top_n]

    @staticmethod
    def _chunk_index(chunk):
        try:
            return int(
                chunk["chunk_id"].rsplit("_", 1)[1]
            )
        except (KeyError, IndexError, ValueError):
            return None

    @staticmethod
    def _find_overlap(previous_text, current_text):
        maximum = min(
            CHUNK_OVERLAP,
            len(previous_text),
            len(current_text)
        )

        for size in range(maximum, 19, -1):
            if previous_text[-size:] == current_text[:size]:
                return size

        return 0

    @classmethod
    def _reconstruct_document_text(cls, chunks):
        documents = {}

        for chunk in chunks:
            document_id = chunk["document_id"]
            page_number = chunk["page"]

            documents.setdefault(
                document_id, {}
            ).setdefault(
                page_number, []
            ).append(chunk)

        reconstructed_documents = []

        for document_id in sorted(documents):
            reconstructed_pages = []

            for page_number in sorted(documents[document_id]):
                page_chunks = documents[document_id][page_number]

                page_chunks.sort(
                    key=lambda item: (
                        cls._chunk_index(item)
                        if cls._chunk_index(item) is not None
                        else float("inf")
                    )
                )

                page_text = ""

                for chunk in page_chunks:
                    current_text = chunk["text"].strip()

                    if not current_text:
                        continue

                    if not page_text:
                        page_text = current_text
                        continue

                    overlap = cls._find_overlap(
                        page_text,
                        current_text
                    )

                    page_text += current_text[overlap:]

                if page_text:
                    reconstructed_pages.append(page_text)

            if reconstructed_pages:
                reconstructed_documents.append(
                    "\n".join(reconstructed_pages)
                )

        return "\n".join(reconstructed_documents)

    @staticmethod
    def _format_project_answer(projects_by_document):
        if not projects_by_document:
            return (
                "No recognized projects were found in the "
                "Projects section of the selected documents."
            )

        answer_sections = []

        for filename, projects in projects_by_document:
            if not projects:
                continue

            document_section = [
                f"## {filename}"
            ]

            for project in projects:
                document_section.extend([
                    "",
                    f"### {project['name']}",
                    f"**Description:** {project['description']}",
                    f"**Source:** {filename}, Page 1"
                ])

            answer_sections.append(
                "\n".join(document_section)
            )

        if not answer_sections:
            return (
                "No recognized projects were found in the "
                "Projects section of the selected documents."
            )

        return "\n\n".join(answer_sections)

    def ask(
        self,
        question,
        document_ids,
        chat_history=None,
        top_k=TOP_K
    ):
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        if not document_ids:
            raise ValueError("Please select at least one document.")

        query_embedding = self.embedding_service.embed_query(
            question.strip()
        )

        vector_results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            document_ids=document_ids
        )

        if not vector_results:
            return {
                "answer": (
                    "I couldn't find relevant information "
                    "in the selected documents."
                ),
                "sources": [],
                "context": ""
            }

        selected_chunks = self.vector_store.get_document_chunks(
            document_ids,
            include_chunk_id=True
        )

        document_names = {
            document["document_id"]: document["filename"]
            for document in self.vector_store.list_documents()
        }

        # Process each selected document independently.
        if self._is_project_question(question):

            projects_by_document = []

            for document_id in document_ids:
                document_chunks = [
                    chunk
                    for chunk in selected_chunks
                    if chunk["document_id"] == document_id
                ]

                if not document_chunks:
                    continue

                document_text = self._reconstruct_document_text(
                    document_chunks
                )

                extracted_projects = extract_projects(
                    document_text
                )

                # Keep only the first occurrence of each title
                # within this individual document.
                unique_projects = []
                seen_titles = set()

                for project in extracted_projects:
                    normalized_name = project["name"].casefold()

                    if normalized_name in seen_titles:
                        continue

                    seen_titles.add(normalized_name)
                    unique_projects.append(project)

                filename = document_names.get(
                    document_id,
                    document_chunks[0].get("filename", "Unknown")
                )

                projects_by_document.append(
                    (filename, unique_projects)
                )

            answer = self._format_project_answer(
                projects_by_document
            )

            return {
                "answer": answer,
                "sources": selected_chunks,
                "context": answer
            }

        # Deterministic skill extraction.
        if self._is_skill_question(question):

            document_text = self._reconstruct_document_text(
                selected_chunks
            )

            extracted_skills = extract_skills(document_text)

            selected_skills = self._select_skill_categories(
                question,
                extracted_skills
            )

            answer = format_skills(selected_skills)

            relevant_sources = self._rank_skill_sources(
                vector_results,
                top_n=3
            )

            context = build_context(
                relevant_sources,
                document_names
            )

            return {
                "answer": answer,
                "sources": relevant_sources,
                "context": context
            }

        # General question: use hybrid RAG.
        self.hybrid_search.index_chunks(selected_chunks)

        hybrid_results = self.hybrid_search.search(
            question=question,
            vector_results=vector_results,
            top_k=top_k
        )

        ranked_results = self.reranker.rerank(
            question=question,
            documents=hybrid_results,
            top_k=RERANK_TOP_K
        )

        context = build_context(
            ranked_results,
            document_names
        )

        answer = self.llm_service.generate_answer(
            question=question,
            context=context,
            chat_history=chat_history
        )

        return {
            "answer": answer,
            "sources": ranked_results,
            "context": context
        }
