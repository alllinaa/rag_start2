"""Проверка метрик на простых примерах: python test_metrics.py"""
import math

from common import hit_at_3, mrr_at_10, ndcg_at_3, precision_at_3


def test_hit():
    assert hit_at_3({"A"}, ["B", "A", "C"]) == 1.0
    assert hit_at_3({"A"}, ["B", "C", "D", "A"]) == 0.0


def test_precision():
    assert precision_at_3({"A", "B", "C", "D"}, ["A", "B", "C"]) == 1.0
    assert precision_at_3({"A", "X"}, ["A", "B", "C"]) == 0.5


def test_mrr_and_ndcg():
    assert mrr_at_10({"A"}, ["B", "A"]) == 0.5
    assert mrr_at_10({"A"}, ["B", "C"]) == 0.0
    assert ndcg_at_3({"A"}, ["A", "B", "C"]) == 1.0
    assert abs(ndcg_at_3({"A"}, ["B", "A", "C"]) - 1 / math.log2(3)) < 1e-9


if __name__ == "__main__":
    test_hit()
    test_precision()
    test_mrr_and_ndcg()
    print("Все проверки пройдены")
