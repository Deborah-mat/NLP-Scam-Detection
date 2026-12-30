import math

import pandas as pd
import pytest

from src.models.evidence import (balance, build_dossier, discriminating_words, evidence_as_reasons, evidence_statistics,
                                 message_signals, nearest_messages, reliability_warnings, score_breakdown, signal_evidence,
                                 strength, word_log_odds)
from src.models.explain import load_baseline


def _files(tmp_path):
    texts = ["URGENT! win a free prize now call 09061701461", "free prize claim now http://x.co", "claim your free prize today",
             "free entry win now call 08001234567", "see you at dinner", "are we still on for lunch",
             "dinner at eight tonight ok", "lunch tomorrow see you"] * 4
    labels = [1, 1, 1, 1, 0, 0, 0, 0] * 4
    ids = list(range(len(texts)))
    splits = ["train"] * 24 + ["val"] * 4 + ["test"] * 4
    pd.DataFrame({"id": ids, "text": texts, "label_bin": labels}).to_csv(tmp_path / "c.csv", index=False)
    pd.DataFrame({"id": ids, "split": splits}).to_csv(tmp_path / "s.csv", index=False)
    return tmp_path / "c.csv", tmp_path / "s.csv"


@pytest.fixture
def setup(tmp_path):
    clean_csv, splits_csv = _files(tmp_path)
    vectorizer, logreg, threshold = load_baseline(clean_csv, splits_csv)
    stats = evidence_statistics(clean_csv, splits_csv, vectorizer)
    return vectorizer, logreg, threshold, stats


def test_strength_scale_follows_jeffreys_thresholds():
    assert strength(1.0) == "faible" and strength(-1.0) == "faible"
    assert strength(math.log2(5)) == "modérée" and strength(math.log2(50)) == "forte" and strength(math.log2(500)) == "très forte"


def test_message_signals_detect_cues_and_lexicon():
    found = message_signals("URGENT! YOU HAVE WON a £500 prize. Call 09061701461 or visit http://prize.co")
    for key in ("url", "phone", "money", "exclamation", "caps", "urgency", "reward", "action"):
        assert found[key], key
    calm = message_signals("see you at dinner tonight")
    assert not any(calm.values())


def test_signal_evidence_weights_have_the_right_sign(setup):
    _, _, _, stats = setup
    rows = {r["key"]: r for r in signal_evidence("free prize call 09061701461 http://x.co", stats)}
    assert rows["phone"]["present"] and rows["phone"]["bits"] > 0 and rows["phone"]["direction"] == "scam"
    assert rows["phone"]["ratio"] == pytest.approx(2 ** rows["phone"]["bits"])
    legit = {r["key"]: r for r in signal_evidence("see you at dinner", stats)}
    assert not legit["phone"]["present"] and legit["phone"]["bits"] < 0     # absence of a cue that scams often have
    assert "scam_bits" in balance(list(rows.values()), stats)


def test_word_log_odds_sign_and_unknown_word(setup):
    _, _, _, stats = setup
    delta_scam, z_scam = word_log_odds("prize", stats)
    delta_legit, z_legit = word_log_odds("dinner", stats)
    assert delta_scam > 0 and z_scam > 0 and delta_legit < 0 and z_legit < 0
    assert word_log_odds("zzzunknown", stats) is None
    rows = discriminating_words("free prize dinner zzzunknown", stats)
    assert {r["word"] for r in rows} == {"free", "prize", "dinner", "zzzunknown"}
    assert [r["known"] for r in rows if r["word"] == "zzzunknown"] == [False]


def test_score_breakdown_is_exact(setup):
    vectorizer, logreg, threshold, _ = setup
    text = "free prize call now dinner"
    result = score_breakdown(text, vectorizer, logreg, threshold)
    assert result["score"] == pytest.approx(float(logreg.decision_function(vectorizer.transform([text]))[0]))
    assert result["margin"] == pytest.approx(result["score"] - result["threshold_score"])


def test_nearest_messages_find_the_same_text(setup):
    vectorizer, _, _, stats = setup
    best = nearest_messages("claim your free prize today", vectorizer, stats, k=2)[0]
    assert best["label"] == "arnaque" and best["similarity"] > 0.9


def test_reliability_warnings():
    trace = {"kept": ["a"] * 10, "unknown": ["a"] * 5, "truncated": True, "tokens": ["a"] * 50, "max_len": 41, "vocab_size": 3648}
    warnings = reliability_warnings(trace, "x" * 400)
    assert len(warnings) == 3
    assert reliability_warnings({"kept": ["a"], "unknown": [], "truncated": False, "tokens": ["a"], "max_len": 41,
                                 "vocab_size": 3}, "see you") == []


def test_dossier_for_a_scam_and_a_legit_message(setup):
    vectorizer, logreg, threshold, stats = setup
    trace = {"kept": ["a"], "unknown": [], "truncated": False, "tokens": ["a"], "max_len": 41, "vocab_size": 10}
    scam = build_dossier("URGENT! free prize call 09061701461", "high", [("A", True), ("B", True), ("C", True)],
                         stats, vectorizer, logreg, threshold, trace)
    assert "risque élevé" in scam["summary"]["decision"] and "Indices structurels" in scam["summary"]["for_scam"]
    reasons = evidence_as_reasons(scam, "high")
    assert reasons and reasons[0][0] == "scam"
    legit = build_dossier("see you at dinner", "low", [("A", False), ("B", False), ("C", False)],
                          stats, vectorizer, logreg, threshold, trace)
    assert "risque faible" in legit["summary"]["decision"]
    assert evidence_as_reasons(legit, "low")[0][0] == "legit"
    mixed = build_dossier("free dinner", "medium", [("A", True), ("B", False), ("C", False)],
                          stats, vectorizer, logreg, threshold, trace)
    assert "1 modèle sur 3" in mixed["summary"]["decision"] and "alerte : A" in mixed["summary"]["decision"]
