"""Zero-shot metrics for Table 1 and Figure 3."""

from collections.abc import Sequence
from math import ceil, fsum
from statistics import fmean

from sklearn.metrics import roc_auc_score


def evaluate(
    correct: Sequence[bool], confidence: Sequence[float] | None = None, *, bins: int = 15
) -> dict[str, float | None]:
    """Use the probability of the chosen answer to rank correct vs. incorrect answers."""
    if not correct:
        raise ValueError("empty evaluation set")
    metrics = {"ACC": fmean(correct)}
    if confidence is None:
        return metrics

    if bins < 1 or len(correct) != len(confidence):
        raise ValueError("expected positive bin count and one confidence per answer")
    # For each bin b, n_b * (accuracy_b - confidence_b) = sum(correct_i - p_i).
    errors = [[] for _ in range(bins)]
    for hit, prob in zip(correct, confidence, strict=True):
        if not 0 <= prob <= 1:
            raise ValueError("confidence must be a probability")
        index = max(0, ceil(bins * prob) - 1)
        errors[index].append(hit - prob)
    metrics["ECE"] = fsum(abs(fsum(group)) for group in errors) / len(correct)
    metrics["AUROC"] = float(roc_auc_score(correct, confidence)) if len(set(correct)) == 2 else None
    return metrics
