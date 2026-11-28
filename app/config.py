
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
VECTOR_DB_DIR = DATA_DIR / "chroma_db"

# Ollama configuration
OLLAMA_BASE_URL = "http://localhost:11434"
CHAT_MODEL = "llama3.2:1b"

# Embedding configuration
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Document processing
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# Retrieval configuration
TOP_K = 8
RERANK_TOP_K = 4

# Application settings
APP_TITLE = "Advanced PDF Intelligence Assistant"
APP_ICON = "📚"
