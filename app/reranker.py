
from sentence_transformers import CrossEncoder


class Reranker:
    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = CrossEncoder(model_name)

    def rerank(self, question, documents, top_k=4):
        if not documents:
            return []

        pairs = [
            (question, document["text"])
            for document in documents
        ]

        scores = self.model.predict(pairs)

        ranked_documents = []

        for document, score in zip(documents, scores):
            ranked_documents.append({
                **document,
                "rerank_score": float(score)
            })

        ranked_documents.sort(
            key=lambda item: item["rerank_score"],
            reverse=True
        )

        return ranked_documents[:top_k]
