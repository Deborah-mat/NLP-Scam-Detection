import pandas as pd

from src.data.split import CLEAN_PATH, SPLITS_PATH, make_splits


def _merged():
    df = pd.read_csv(CLEAN_PATH)
    return df.merge(pd.read_csv(SPLITS_PATH), on="id")


def test_every_id_in_exactly_one_split():
    df = pd.read_csv(CLEAN_PATH)
    splits = pd.read_csv(SPLITS_PATH)
    assert splits["id"].is_unique
    assert set(splits["id"]) == set(df["id"])
    assert set(splits["split"]) == {"train", "val", "test"}


def test_no_text_overlap_between_splits():
    m = _merged()
    m["key"] = m["text"].str.lower()
    nb = m.groupby("key")["split"].nunique()
    assert (nb == 1).all()


def test_proportions():
    m = _merged()
    share = m["split"].value_counts(normalize=True)
    assert abs(share["train"] - 0.70) < 0.01
    assert abs(share["val"] - 0.15) < 0.01
    assert abs(share["test"] - 0.15) < 0.01


def test_stratification():
    m = _merged()
    overall = m["label_bin"].mean()
    for _, g in m.groupby("split"):
        assert abs(g["label_bin"].mean() - overall) < 0.01


def test_deterministic():
    df = pd.read_csv(CLEAN_PATH)
    pd.testing.assert_frame_equal(make_splits(df), make_splits(df))