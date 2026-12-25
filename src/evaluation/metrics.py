import numpy as np
from scipy import stats
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score)


def evaluate(y_true, probabilities, threshold):
    # Turns probabilities into 0/1 decisions, then computes the 4 metrics.
    predictions = (np.asarray(probabilities) >= threshold).astype(int)
    return {
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions),
        "f1": f1_score(y_true, predictions),
        "pr_auc": average_precision_score(y_true, probabilities),
    }


def choose_threshold(y_true, probabilities):
    # Best-F1 cut-off. Use on VALIDATION only, never on test.
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    f1_values = 2 * precision[:-1] * recall[:-1] / np.clip(
        precision[:-1] + recall[:-1], 1e-9, None)
    return float(thresholds[int(np.argmax(f1_values))])


def bootstrap_ci(y_true, probabilities, threshold, metric="f1",
                 n_boot=1000, seed=42):
    # 95% interval: redraw the test set with replacement n_boot times.
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        scores.append(evaluate(y_true[idx], probabilities[idx], threshold)[metric])
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def mcnemar_exact(y_true, pred_a, pred_b):
    # Exact McNemar: only messages where exactly one model is right count.
    y_true, pred_a, pred_b = (np.asarray(v) for v in (y_true, pred_a, pred_b))
    correct_a, correct_b = pred_a == y_true, pred_b == y_true
    only_a = int((correct_a & ~correct_b).sum())
    only_b = int((~correct_a & correct_b).sum())
    if only_a + only_b == 0:
        return only_a, only_b, 1.0
    return only_a, only_b, float(stats.binomtest(only_a, only_a + only_b, 0.5).pvalue)