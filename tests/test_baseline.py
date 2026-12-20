from pathlib import Path

import pandas as pd
import pytest

from src.data.split import CLEAN_PATH, SPLITS_PATH
from src.evaluation.metrics import choose_threshold, evaluate
from src.models.baseline import predict_proba, train_baseline


@pytest.mark.skipif(not (Path(CLEAN_PATH).exists() and Path(SPLITS_PATH).exists()),
                    reason="run `python -m src.data.split` first")
def test_baseline_matches_notebook():
    clean = pd.read_csv(CLEAN_PATH)
    splits = pd.read_csv(SPLITS_PATH)[["id", "split"]]
    df = clean.merge(splits, on="id")      # check the column names with print(df.columns)
    train, val, test = (df[df["split"] == s] for s in ("train", "val", "test"))

    vec, model = train_baseline(train["text"], train["label_bin"])
    threshold = choose_threshold(val["label_bin"], predict_proba(vec, model, val["text"]))
    result = evaluate(test["label_bin"], predict_proba(vec, model, test["text"]), threshold)

    assert result["f1"] == pytest.approx(0.9485, abs=0.002)
    assert result["pr_auc"] == pytest.approx(0.9903, abs=0.002)