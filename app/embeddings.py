
from sentence_transformers import SentenceTransformer


class EmbeddingService:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts):
        if not texts:
            return []

        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        return embeddings.tolist()

    def embed_query(self, query):
        embedding = self.model.encode(
            query,
            normalize_embeddings=True
        )

        return embedding.tolist()
