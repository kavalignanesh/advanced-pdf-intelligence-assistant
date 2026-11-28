
def calculate_hit_at_k(retrieved_ids, relevant_ids, k):
    if k <= 0:
        raise ValueError("k must be greater than zero.")

    if not relevant_ids:
        return 0.0

    top_results = retrieved_ids[:k]

    return float(
        any(item in relevant_ids for item in top_results)
    )


def calculate_precision_at_k(retrieved_ids, relevant_ids, k):
    if k <= 0:
        raise ValueError("k must be greater than zero.")

    top_results = retrieved_ids[:k]

    if not top_results:
        return 0.0

    relevant_count = sum(
        item in relevant_ids for item in top_results
    )

    return relevant_count / k


def calculate_recall_at_k(retrieved_ids, relevant_ids, k):
    if k <= 0:
        raise ValueError("k must be greater than zero.")

    if not relevant_ids:
        return 0.0

    top_results = retrieved_ids[:k]

    relevant_count = sum(
        item in relevant_ids for item in top_results
    )

    return relevant_count / len(relevant_ids)


def calculate_mrr(retrieved_ids, relevant_ids):
    if not relevant_ids:
        return 0.0

    for rank, item in enumerate(retrieved_ids, start=1):
        if item in relevant_ids:
            return 1 / rank

    return 0.0


def evaluate_retrieval(retrieved_ids, relevant_ids, k=5):
    """
    Calculate multiple retrieval evaluation metrics.
    """

    return {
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
        )
    }
