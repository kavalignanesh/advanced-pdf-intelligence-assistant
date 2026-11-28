
from app.config import TOP_K
from app.embeddings import EmbeddingService
from app.vector_store import VectorStore


class RetrievalService:
    def __init__(self, embedding_service=None, vector_store=None):
        self.embedding_service = embedding_service or EmbeddingService()
        self.vector_store = vector_store or VectorStore()

    def retrieve(self, question, document_ids=None, top_k=TOP_K):
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        query_embedding = self.embedding_service.embed_query(
            question.strip()
        )

        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            document_ids=document_ids
        )

        return results
