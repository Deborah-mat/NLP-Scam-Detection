import numpy as np
import pytest

from src.analysis.extra_analyses import binary_report, expected_precision


def test_binary_report_counts_and_macro_f1():
    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_pred = np.array([0, 0, 0, 1, 1, 0])
    report = binary_report(y_true, y_pred)
    assert (report["TN"], report["FP"], report["FN"], report["TP"]) == (3, 1, 1, 1)
    assert report["macro_F1"] == pytest.approx((report["F1_scam"] + report["F1_legit"]) / 2)


def test_expected_precision_is_unchanged_at_same_prevalence_and_drops_when_scams_are_rarer():
    # 10 % scams, recall 0.9, false-alarm rate 0.01 -> precision = 0.09 / (0.09 + 0.009) = 0.909
    assert expected_precision(0.9, 0.01, 0.10) == pytest.approx(0.9090909, abs=1e-6)
    assert expected_precision(0.9, 0.01, 0.01) < expected_precision(0.9, 0.01, 0.10)
