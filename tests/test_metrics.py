import numpy as np
import pytest

from src.evaluation.metrics import (bootstrap_ci, choose_threshold, evaluate,
                                    mcnemar_exact)

Y = [1, 1, 1, 0, 0, 0]
P = [0.9, 0.8, 0.3, 0.6, 0.2, 0.1]


def test_evaluate_by_hand():
    # Threshold 0.5 -> predictions 1,1,0,1,0,0 -> 2 true pos, 1 false pos, 1 false neg
    r = evaluate(Y, P, 0.5)
    assert r["precision"] == pytest.approx(2 / 3)
    assert r["recall"] == pytest.approx(2 / 3)
    assert r["f1"] == pytest.approx(2 / 3)
    assert r["pr_auc"] == pytest.approx(0.9167, abs=1e-3)


def test_choose_threshold_by_hand():
    # Best F1 (0.857) is reached with cut-off 0.3: 3 scams found, 1 false alarm
    assert choose_threshold(Y, P) == pytest.approx(0.3)


def test_mcnemar_same_as_notebook():
    y = [1] * 7
    a = [1, 1, 1, 1, 0, 0, 1]     # A alone is right on 4 messages
    b = [0, 0, 0, 0, 1, 1, 1]     # B alone is right on 2 messages
    only_a, only_b, p = mcnemar_exact(y, a, b)
    assert (only_a, only_b) == (4, 2)
    assert p == pytest.approx(0.6875, abs=1e-4)


def test_bootstrap_perfect_model():
    y = np.array([1] * 50 + [0] * 50)
    proba = np.where(y == 1, 0.9, 0.1)
    low, high = bootstrap_ci(y, proba, 0.5)
    assert (low, high) == (1.0, 1.0)