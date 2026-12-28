
import chromadb

from app.config import VECTOR_DB_DIR


class VectorStore:

    def __init__(self, collection_name="pdf_documents"):
        self.client = chromadb.PersistentClient(
            path=str(VECTOR_DB_DIR)
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def add_documents(
        self,
        chunks,
        embeddings,
        document_id,
        filename=None
    ):
        if not chunks:
            return

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Number of chunks must match number of embeddings."
            )

        ids = [
            f"{document_id}_{index}"
            for index in range(len(chunks))
        ]

        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=[chunk["text"] for chunk in chunks],
            metadatas=[
                {
                    "page": chunk["page"],
                    "document_id": document_id,
                    "filename": filename or "Unknown"
                }
                for chunk in chunks
            ]
        )

    def search(
        self,
        query_embedding,
        top_k=8,
        document_ids=None
    ):
        if top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero."
            )

        if document_ids is not None and not document_ids:
            return []

        where = None

        if document_ids is not None:
            where = {
                "document_id": {"$in": document_ids}
            }

        matching_records = self.collection.get(
            where=where,
            include=["metadatas"]
        )

        matching_count = len(matching_records["ids"])

        if matching_count == 0:
            return []

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, matching_count),
            where=where,
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        matches = []

        for chunk_id, text, metadata, distance in zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):
            matches.append({
                "chunk_id": chunk_id,
                "text": text,
                "page": metadata["page"],
                "document_id": metadata["document_id"],
                "filename": metadata.get("filename", "Unknown"),
                "score": 1 - distance
            })

        return matches

    @staticmethod
    def _chunk_sort_key(chunk):
        chunk_id = chunk["chunk_id"]

        try:
            chunk_index = int(chunk_id.rsplit("_", 1)[1])
        except (IndexError, ValueError):
            chunk_index = float("inf")

        return (
            chunk["document_id"],
            chunk_index
        )

    def get_document_chunks(
        self,
        document_ids,
        include_chunk_id=False
    ):
        if not document_ids:
            return []

        results = self.collection.get(
            where={
                "document_id": {"$in": document_ids}
            },
            include=["documents", "metadatas"]
        )

        chunks = []

        for chunk_id, text, metadata in zip(
            results["ids"],
            results["documents"],
            results["metadatas"]
        ):
            chunk = {
                "text": text,
                "page": metadata["page"],
                "document_id": metadata["document_id"],
                "filename": metadata.get(
                    "filename", "Unknown"
                )
            }

            if include_chunk_id:
                chunk["chunk_id"] = chunk_id

            chunks.append(chunk)

        if include_chunk_id:
            chunks.sort(key=self._chunk_sort_key)

        return chunks

    def list_documents(self):
        results = self.collection.get(
            include=["metadatas"]
        )

        documents = {}

        for metadata in results["metadatas"]:
            document_id = metadata["document_id"]

            if document_id not in documents:
                documents[document_id] = {
                    "document_id": document_id,
                    "filename": metadata.get(
                        "filename", "Unknown"
                    ),
                    "chunks": 0
                }

            documents[document_id]["chunks"] += 1

        return list(documents.values())
