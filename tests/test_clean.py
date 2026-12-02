import pandas as pd

from src.data.clean import fix_replacement_char, normalize_spaces

OUT = "data/processed/mendeley_clean.csv"


def test_fix_replacement_char():
    assert fix_replacement_char("It\ufffds ok") == "It's ok"
    assert fix_replacement_char("refund \ufffd305.96") == "refund £305.96"
    assert "\ufffd" not in fix_replacement_char("later\ufffd")


def test_normalize_spaces():
    assert normalize_spaces("\t a   b \n") == "a b"


def test_clean_file():
    df = pd.read_csv(OUT)
    assert df["text"].notna().all() and (df["text"].str.len() > 0).all()
    assert set(df["label_3"]) == {"ham", "spam", "smishing"}
    assert not df["text"].str.lower().duplicated().any()
    assert df["id"].is_unique
    assert (df["label_bin"] == (df["label_3"] != "ham")).all()
    assert not df["text"].str.contains("\ufffd").any()


def test_ambiguous_only_among_scams():
    df = pd.read_csv(OUT)
    assert (df.loc[df["ambiguous_3"] == 1, "label_bin"] == 1).all()