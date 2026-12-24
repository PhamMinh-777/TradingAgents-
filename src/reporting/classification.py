"""Offline DEC-003 diagnostics adapted from vn-banking-llm-agents 546e462.

The caller supplies labels already aligned by session. Missing outcomes are
unresolved, never a fourth class or an implicit SIDEWAYS observation.
"""
from collections import Counter

from src.utils.config import load_research_config


def score_three_class(actual, predicted):
    """Score all configured classes, including zero-support classes in macro F1."""
    classes = load_research_config()["task"]["classes"]
    counts = Counter()
    unresolved = 0
    for truth, prediction in zip(actual, predicted, strict=True):
        if prediction not in classes:
            raise ValueError(f"Unexpected prediction: {prediction!r}")
        if truth is None:
            unresolved += 1
            continue
        if truth not in classes:
            raise ValueError(f"Unexpected realized label: {truth!r}")
        counts[truth, prediction] += 1

    n = counts.total()
    correct = sum(counts[c, c] for c in classes)
    by_class = {}
    for c in classes:
        support = sum(counts[c, other] for other in classes)
        predicted_count = sum(counts[other, c] for other in classes)
        denominator = support + predicted_count
        f1 = 2 * counts[c, c] / denominator if denominator else 0.0
        by_class[c] = {"support": support, "f1": f1 if n else None}
    return {
        "n_samples": n,
        "unresolved": unresolved,
        "accuracy": correct / n if n else None,
        "f1_macro": sum(v["f1"] for v in by_class.values()) / len(classes) if n else None,
        "f1_weighted": sum(v["support"] * v["f1"] for v in by_class.values()) / n if n else None,
        "per_class": by_class,
        "confusion_actual_by_predicted": {
            c: {p: counts[c, p] for p in classes} for c in classes
        },
    }
