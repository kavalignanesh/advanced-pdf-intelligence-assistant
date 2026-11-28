
from rank_bm25 import BM25Okapi


class HybridSearch:
    def __init__(self, rrf_k=60):
        self.rrf_k = rrf_k
        self.bm25 = None
        self.chunks = []

    def index_chunks(self, chunks):
        self.chunks = chunks

        tokenized_documents = [
            chunk["text"].lower().split()
            for chunk in chunks
        ]

        self.bm25 = (
            BM25Okapi(tokenized_documents)
            if tokenized_documents else None
        )

    def search(self, question, vector_results, top_k=8):
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if not self.chunks:
            return vector_results[:top_k]

        query_tokens = question.lower().split()
        keyword_scores = self.bm25.get_scores(query_tokens)

        keyword_ranking = sorted(
            range(len(keyword_scores)),
            key=lambda index: keyword_scores[index],
            reverse=True
        )

        rrf_scores = {}
        chunk_lookup = {}

        for rank, index in enumerate(keyword_ranking, start=1):
            chunk = self.chunks[index]
            chunk_id = (
                chunk["document_id"],
                chunk["page"],
                chunk["text"]
            )

            chunk_lookup[chunk_id] = chunk
            rrf_scores[chunk_id] = (
                rrf_scores.get(chunk_id, 0.0)
                + 1 / (self.rrf_k + rank)
            )

        for rank, result in enumerate(vector_results, start=1):
            chunk_id = (
                result["document_id"],
                result["page"],
                result["text"]
            )

            chunk_lookup[chunk_id] = result
            rrf_scores[chunk_id] = (
                rrf_scores.get(chunk_id, 0.0)
                + 1 / (self.rrf_k + rank)
            )

        ranked_results = []

        for chunk_id, score in rrf_scores.items():
            ranked_results.append({
                **chunk_lookup[chunk_id],
                "hybrid_score": score
            })

        ranked_results.sort(
            key=lambda item: item["hybrid_score"],
            reverse=True
        )

        return ranked_results[:top_k]
