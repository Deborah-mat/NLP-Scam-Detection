import pandas as pd
import pytest
import torch

from src.data.encode import PAD, UNK
from src.models.explain import (class_statistics, load_baseline, load_char_svm, message_features,
                                pipeline_trace, risk_level, word_table)
from src.models.rnn import RNNClassifier


def _files(tmp_path):
    texts = ["win a free prize now call 09061701461", "free prize claim now http://x.co", "claim your free prize today",
             "free entry win now call 08001234567", "see you at dinner", "are we still on for lunch",
             "dinner at eight tonight ok", "lunch tomorrow see you"] * 4
    labels = [1, 1, 1, 1, 0, 0, 0, 0] * 4
    ids = list(range(len(texts)))
    splits = ["train"] * 24 + ["val"] * 4 + ["test"] * 4
    pd.DataFrame({"id": ids, "text": texts, "label_bin": labels}).to_csv(tmp_path / "c.csv", index=False)
    pd.DataFrame({"id": ids, "split": splits}).to_csv(tmp_path / "s.csv", index=False)
    return tmp_path / "c.csv", tmp_path / "s.csv"


def test_message_features_finds_url_phone_money_and_caps():
    f = message_features("URGENT! Win £500 now. Call 09061701461 or visit http://prize.co/x")
    assert f["urls"] and f["phones"] and f["money"] and f["exclamations"] == 1
    assert f["uppercase_share"] > 0.1
    clean = message_features("see you at dinner tonight")
    assert not clean["urls"] and not clean["phones"] and not clean["money"]


def test_statistics_and_word_table(tmp_path):
    clean_csv, splits_csv = _files(tmp_path)
    stats = class_statistics(clean_csv, splits_csv)
    assert stats["phone"]["scam"] > stats["phone"]["legit"] and stats["n_scam"] + stats["n_legit"] == 24
    vectorizer, logreg, _ = load_baseline(clean_csv, splits_csv)
    words = word_table("free prize call 09061701461 http://x.co", vectorizer, logreg, stats)
    assert words[0]["weight"] > 0 and {"word", "in_scams_pct", "in_legit_pct"} <= set(words[0])


def test_char_svm_separates_the_two_groups(tmp_path):
    vectorizer, svm, threshold = load_char_svm(*_files(tmp_path))
    scores = svm.decision_function(vectorizer.transform(["free prize claim now", "see you at dinner"]))
    assert scores[0] > scores[1]


def test_pipeline_trace_values_are_consistent():
    torch.manual_seed(0)
    model = RNNClassifier(vocab_size=6, emb_dim=8, hidden=4, bidirectional=True)
    vocab = {"<pad>": PAD, "<unk>": UNK, "free": 2, "prize": 3, "now": 4, "call": 5}
    trace = pipeline_trace("  FREE   prize zzz now ", model, vocab, max_len=6)
    assert trace["cleaned"] == "FREE prize zzz now" and trace["tokens"] == ["free", "prize", "zzz", "now"]
    assert trace["ids"] == [2, 3, UNK, 4] and trace["unknown"] == ["zzz"] and trace["padding"] == 2
    assert trace["length"] == 4 and not trace["truncated"] and trace["bidirectional"] and trace["emb_dim"] == 8
    assert pipeline_trace("free " * 10, model, vocab, max_len=6)["truncated"]


def test_risk_level_follows_agreement():
    assert risk_level([("a", True), ("b", True)])[0] == "high"
    assert risk_level([("a", False), ("b", False)])[0] == "low"
    assert risk_level([("a", True), ("b", False)])[0] == "medium"
