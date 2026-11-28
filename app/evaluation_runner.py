
import json
import time

from app.config import BASE_DIR
from app.embeddings import EmbeddingService
from app.vector_store import VectorStore

from app.evaluation import (
    calculate_hit_at_k,
    calculate_precision_at_k,
    calculate_recall_at_k,
    calculate_mrr
)


def run_evaluation(k=5):
    """
    Evaluate vector retrieval using a manually labelled dataset.
    Returns individual and aggregate evaluation metrics.
    """

    dataset_path = BASE_DIR / "data" / "evaluation_dataset.json"

    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {dataset_path}"
        )

    with open(dataset_path, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not dataset:
        raise ValueError("Evaluation dataset is empty.")

    embedding_service = EmbeddingService()
    vector_store = VectorStore()

    question_results = []

    for item in dataset:
        question = item["question"]
        relevant_ids = item["relevant_chunk_ids"]

        query_embedding = embedding_service.embed_query(question)

        start_time = time.perf_counter()

        retrieved_results = vector_store.search(
            query_embedding=query_embedding,
            top_k=k
        )

        latency = time.perf_counter() - start_time

        retrieved_ids = [
            result["chunk_id"]
            for result in retrieved_results
        ]

        metrics = {
            f"Hit@{k}": calculate_hit_at_k(
                retrieved_ids, relevant_ids, k
            ),
            f"Precision@{k}": calculate_precision_at_k(
                retrieved_ids, relevant_ids, k
            ),
            f"Recall@{k}": calculate_recall_at_k(
                retrieved_ids, relevant_ids, k
            ),
            "MRR": calculate_mrr(
                retrieved_ids, relevant_ids
            ),
            "Latency (ms)": round(latency * 1000, 2)
        }

        question_results.append({
            "question": question,
            "metrics": metrics,
            "retrieved_ids": retrieved_ids,
            "relevant_ids": relevant_ids
        })

    metric_names = question_results[0]["metrics"].keys()

    average_metrics = {}

    for metric_name in metric_names:
        average_metrics[metric_name] = round(
            sum(
                result["metrics"][metric_name]
                for result in question_results
            ) / len(question_results),
            4
        )

    return {
        "total_questions": len(question_results),
        "average_metrics": average_metrics,
        "question_results": question_results
    }


if __name__ == "__main__":

    print("\n========== RAG EVALUATION RESULTS ==========")

    results = run_evaluation(k=5)

    print("\nTotal Questions:", results["total_questions"])

    print("\nAVERAGE METRICS")

    for metric, value in results["average_metrics"].items():
        print(f"{metric}: {value}")

    print("\nINDIVIDUAL QUESTION RESULTS")

    for index, result in enumerate(
        results["question_results"],
        start=1
    ):
        print(f"\nQuestion {index}: {result['question']}")

        for metric, value in result["metrics"].items():
            print(f"{metric}: {value}")

        print("Retrieved Chunks:", result["retrieved_ids"])
