
import pytest

from app.evaluation import (
    calculate_hit_at_k,
    calculate_precision_at_k,
    calculate_recall_at_k,
    calculate_mrr,
)


def test_hit_at_k():
    retrieved = ["A", "B", "C"]
    relevant = ["B"]

    assert calculate_hit_at_k(retrieved, relevant, 2) == 1.0


def test_hit_at_k_no_match():
    assert calculate_hit_at_k(["A", "B"], ["C"], 2) == 0.0


def test_precision_at_k():
    assert calculate_precision_at_k(
        ["A", "B", "C", "D"], ["A", "C"], 4
    ) == 0.5


def test_recall_at_k():
    assert calculate_recall_at_k(
        ["A", "B"], ["A", "B", "C"], 2
    ) == pytest.approx(2 / 3)


def test_mrr():
    assert calculate_mrr(
        ["A", "B", "C"], ["C"]
    ) == pytest.approx(1 / 3)


def test_mrr_no_match():
    assert calculate_mrr(["A", "B"], ["C"]) == 0.0


def test_precision_invalid_k():
    with pytest.raises(ValueError):
        calculate_precision_at_k(["A"], ["A"], 0)
