
import hashlib

import streamlit as st

from app.config import APP_TITLE, APP_ICON, TOP_K
from app.rag_pipeline import RAGPipeline
from app.evaluation_dashboard import render_dashboard


st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide"
)


@st.cache_resource
def get_pipeline():
    return RAGPipeline()


def render_sources(sources):
    """Display retrieved PDF passages with metadata and previews."""

    if not sources:
        return

    with st.expander(f"📚 View Sources ({len(sources)})"):

        for index, source in enumerate(sources, start=1):

            filename = source.get("filename", "Unknown document")
            page = source.get("page", "Unknown")
            text = source.get("text", "")

            st.markdown(
                f"**Source {index}: {filename} — Page {page}**"
            )

            if "rerank_score" in source:
                st.caption(
                    f"Reranker score: {source['rerank_score']:.4f}"
                )

            elif "hybrid_score" in source:
                st.caption(
                    f"Hybrid score: {source['hybrid_score']:.4f}"
                )

            elif "score" in source:
                st.caption(
                    f"Cosine similarity score: {source['score']:.4f}"
                )

            if len(text) > 600:
                st.write(text[:600].strip() + "...")

                with st.expander("Read full retrieved passage"):
                    st.write(text)
            else:
                st.write(text)

            if index < len(sources):
                st.divider()


def render_chatbot():

    st.title("📚 Advanced PDF Intelligence Assistant")

    st.caption(
        "Upload documents, ask questions, and explore "
        "answers grounded in your PDFs."
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if "processed_documents" not in st.session_state:
        st.session_state.processed_documents = set()

    try:
        pipeline = get_pipeline()

    except Exception as error:
        st.error(f"Could not initialize the RAG pipeline: {error}")
        st.info(
            "Check that the required embedding and reranking "
            "models are available."
        )
        return

    with st.sidebar:

        st.header("📂 Document Manager")

        uploaded_files = st.file_uploader(
            "Upload PDF documents",
            type=["pdf"],
            accept_multiple_files=True,
            key="chat_pdf_uploader"
        )

        if uploaded_files:

            for uploaded_file in uploaded_files:

                pdf_bytes = uploaded_file.getvalue()
                document_id = hashlib.sha256(pdf_bytes).hexdigest()

                if document_id not in st.session_state.processed_documents:

                    with st.spinner(
                        f"Processing {uploaded_file.name}..."
                    ):

                        try:
                            result = pipeline.process_pdf(
                                pdf_bytes,
                                uploaded_file.name
                            )

                            st.session_state.processed_documents.add(
                                result["document_id"]
                            )

                            st.success(
                                f"Processed {result['filename']} "
                                f"({result['pages']} pages, "
                                f"{result['chunks']} chunks)"
                            )

                        except Exception as error:
                            st.error(
                                f"Error processing "
                                f"{uploaded_file.name}: {error}"
                            )

        st.divider()

        st.subheader("📄 Available Documents")

        documents = pipeline.list_documents()

        if documents:

            document_options = {
                document["filename"]: document["document_id"]
                for document in documents
            }

            selected_names = st.multiselect(
                "Select documents for questions",
                options=list(document_options.keys()),
                default=list(document_options.keys())
            )

            selected_document_ids = [
                document_options[name]
                for name in selected_names
            ]

            for document in documents:
                st.caption(
                    f"📄 {document['filename']} "
                    f"— {document['chunks']} chunks"
                )

        else:
            st.info("Upload a PDF to get started.")
            selected_document_ids = []

        st.divider()

        st.subheader("⚙️ Retrieval Settings")

        top_k = st.slider(
            "Retrieval results",
            min_value=2,
            max_value=15,
            value=TOP_K
        )

        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

    if not selected_document_ids:
        st.info(
            "Upload a PDF and select at least one document "
            "from the sidebar to start chatting."
        )
        return

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])
            render_sources(message.get("sources", []))

    question = st.chat_input(
        "Ask a question about your selected documents..."
    )

    if question:

        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner(
                "Searching documents and generating answer..."
            ):

                try:
                    previous_messages = [
                        {
                            "role": message["role"],
                            "content": message["content"]
                        }
                        for message in st.session_state.chat_history[:-1]
                    ]

                    result = pipeline.ask(
                        question=question,
                        document_ids=selected_document_ids,
                        chat_history=previous_messages,
                        top_k=top_k
                    )

                    answer = result["answer"]
                    sources = result["sources"]

                    st.markdown(answer)
                    render_sources(sources)

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                except Exception as error:

                    error_message = f"Something went wrong: {error}"

                    st.error(error_message)

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": error_message
                    })


def main():

    with st.sidebar:

        st.title("📚 PDF Intelligence")
        st.divider()

        selected_page = st.radio(
            "Navigation",
            ["💬 PDF Chatbot", "📊 Evaluation Dashboard"],
            key="main_navigation"
        )

    if selected_page == "💬 PDF Chatbot":

        render_chatbot()

    else:

        render_dashboard()


if __name__ == "__main__":
    main()
