# Advanced PDF Intelligence Assistant

An AI-powered PDF question-answering application built with Python, Streamlit, Retrieval-Augmented Generation (RAG), and locally hosted LLMs.

Upload PDF documents, ask questions in natural language, retrieve relevant information, and receive answers grounded in your documents.

## Features

- **Multiple PDF Uploads:** Upload and select multiple PDF documents for querying.
- **PDF Text Extraction:** Extract text page by page while preserving line breaks.
- **Text Chunking:** Split document content into overlapping chunks while retaining page information.
- **Semantic Search:** Generate embeddings using Sentence Transformers and store them in ChromaDB.
- **Hybrid Retrieval:** Combine vector search and keyword-based retrieval.
- **Reranking:** Reorder retrieved passages using a Cross-Encoder model.
- **Local LLM Integration:** Generate answers using Ollama and Llama 3.2 1B.
- **Source References:** Display retrieved passages with document names and page numbers.
- **Structured Extraction:** Extract project and technical-skill information from supported resume formats.
- **Evaluation Dashboard:** Measure retrieval performance using Hit@K, Precision@K, Recall@K, MRR, and search latency.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Frontend | Streamlit |
| LLM | Ollama, Llama 3.2 1B |
| Embeddings | Sentence Transformers, all-MiniLM-L6-v2 |
| Vector Database | ChromaDB |
| Keyword Retrieval | BM25 |
| Reranking | Cross-Encoder, ms-marco-MiniLM-L-6-v2 |
| PDF Processing | pypdf |
| Testing | pytest |

## Architecture

```text
              PDF Documents
                    |
                    v
             PDF Text Extraction
                    |
                    v
               Text Chunking
                    |
                    v
           Sentence Transformer
               Embeddings
                    |
                    v
              ChromaDB
                    |
                    v
User Question --> Retrieval
                    |
             +------+------+
             |             |
             v             v
        Vector Search   BM25 Search
             |             |
             +------+------+
                    |
                    v
                Reranking
                    |
                    v
              Context Builder
                    |
                    v
              Ollama LLM
               Llama 3.2
                    |
                    v
          Grounded PDF Answer
                    |
                    v
          Sources and Page Numbers
```

## Project Structure

```text
Advanced-PDF-Chatbot/
│
├── app/
│   ├── __init__.py
│   ├── ui.py
│   ├── config.py
│   ├── document_processor.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retrieval.py
│   ├── hybrid_search.py
│   ├── reranker.py
│   ├── context_builder.py
│   ├── llm.py
│   ├── rag_pipeline.py
│   ├── project_extractor.py
│   ├── skills_extractor.py
│   ├── evaluation.py
│   ├── evaluation_runner.py
│   └── evaluation_dashboard.py
│
├── tests/
│   ├── test_chunking.py
│   ├── test_context_builder.py
│   ├── test_document_processor.py
│   ├── test_evaluation.py
│   ├── test_hybrid_search.py
│   ├── test_project_extractor.py
│   ├── test_reranker.py
│   ├── test_skills_extractor.py
│   ├── test_source_ranking.py
│   └── test_vector_store.py
│
├── data/                  # Generated data and vector database
├── screenshots/           # Application screenshots
├── .gitignore
└── requirements.txt
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/kavalignanesh/advanced-pdf-intelligence-assistant.git
cd advanced-pdf-intelligence-assistant
```

### 2. Create a Python Environment

Python 3.11 is recommended.

Using Conda:

```bash
conda create -n pdfchat python=3.11
conda activate pdfchat
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Install and Configure Ollama

Download Ollama:

https://ollama.com/download

Pull the required language model:

```bash
ollama pull llama3.2:1b
```

Make sure the Ollama service is running locally at:

```text
http://localhost:11434
```

If Ollama is not already running, start it in a separate terminal:

```bash
ollama serve
```

You can confirm that the model is installed with `ollama list`.

The application uses the `llama3.2:1b` model by default.

### 5. Run the Application

From the project root directory:

```bash
python -m streamlit run app/ui.py
```

Open the local Streamlit URL displayed in your terminal, usually:

```text
http://localhost:8501
```

## How to Use

1. Launch the application.
2. Open the PDF Chatbot section.
3. Upload one or more PDF documents using the sidebar.
4. Wait for document processing and indexing to finish.
5. Select the documents you want to query.
6. Enter a question in the chat interface.
7. Review the generated answer and expand the sources section to inspect retrieved passages.
8. Open the Evaluation Dashboard to run the retrieval benchmark when its local evaluation dataset is available.

## Retrieval Evaluation

The application includes an evaluation dashboard with the following metrics:

- **Hit@K:** Measures whether at least one relevant chunk appears in the retrieved results.
- **Precision@K:** Measures the proportion of retrieved chunks that are relevant.
- **Recall@K:** Measures the proportion of relevant chunks successfully retrieved.
- **Mean Reciprocal Rank (MRR):** Measures the ranking position of the first relevant result.
- **Search Latency:** Measures vector retrieval time.

The benchmark uses manually labelled questions and relevant chunk IDs from a local evaluation dataset.

The evaluation dataset is not included in the repository. To run the dashboard, provide `data/evaluation_dataset.json` and ensure the corresponding documents are indexed locally.

**Note:** The current benchmark evaluates vector retrieval, not the complete answer-generation pipeline. Results should be interpreted as preliminary.

## Testing

Run the test suite from the project root:

```bash
python -m pytest
```

## Current Limitations

- Text extraction is designed for text-based PDFs. Scanned PDFs require OCR, which is not currently implemented.
- The evaluation dashboard requires a locally prepared evaluation dataset.
- The default language model runs locally through Ollama.
- Structured project and skill extraction currently uses predefined resume-oriented terminology.

## Future Improvements

- Improve retrieval accuracy and answer grounding.
- Improve extraction of internship and professional experience details.
- Add OCR support for scanned PDFs.
- Expand evaluation to include answer quality and end-to-end RAG performance.
- Improve document management and chat experience.

## Author

**Gnanesh Kavali**

- GitHub: https://github.com/kavalignanesh
- LinkedIn: https://www.linkedin.com/in/gnaneshkavali/

---

If you find this project useful, consider giving the repository a star!
