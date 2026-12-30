import pandas as pd

from src.models.explain import choose_threshold, feature_contributions, load_baseline, word_weights


def _tiny_files(tmp_path):
    texts = ["win a free prize now", "free prize claim now", "claim your free prize", "free entry win now",
             "see you at dinner", "are we still on for lunch", "dinner at eight tonight ok", "lunch tomorrow see you"] * 3
    labels = [1, 1, 1, 1, 0, 0, 0, 0] * 3
    ids = list(range(len(texts)))
    splits = ["train"] * 16 + ["val"] * 4 + ["test"] * 4
    pd.DataFrame({"id": ids, "text": texts, "label_bin": labels}).to_csv(tmp_path / "clean.csv", index=False)
    pd.DataFrame({"id": ids, "split": splits}).to_csv(tmp_path / "splits.csv", index=False)
    return tmp_path / "clean.csv", tmp_path / "splits.csv"


def test_choose_threshold_separates_two_groups():
    assert 0.2 < choose_threshold([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) <= 0.8


def test_baseline_weights_point_scam_words_up_and_normal_words_down(tmp_path):
    vectorizer, model, threshold = load_baseline(*_tiny_files(tmp_path))
    weights = dict(feature_contributions("free prize dinner", vectorizer, model))
    assert weights["free"] > 0 and weights["prize"] > 0 and weights["dinner"] < 0
    per_word = dict(word_weights("Free prize dinner", vectorizer, model))
    assert per_word["Free"] > 0 and per_word["dinner"] < 0
