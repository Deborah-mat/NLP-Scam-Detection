"""Step 2: reproducible train / validation / test split.

Usage (from the repository root):
    python -m src.data.split
Input : data/processed/mendeley_clean.csv
Output: data/processed/splits.csv   (columns: id, split)
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

CLEAN_PATH = Path("data/processed/mendeley_clean.csv")
SPLITS_PATH = Path("data/processed/splits.csv")

SEED = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15  # share of the WHOLE dataset


def make_splits(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Split 70/15/15, stratified on label_3 (which also preserves the binary label)."""
    train_val_ids, test_ids = train_test_split(
        df["id"], test_size=TEST_SIZE, stratify=df["label_3"], random_state=seed
    )
    sub = df[df["id"].isin(train_val_ids)]
    # validation must be 15% of the total, i.e. 0.15 / 0.85 of what remains
    train_ids, val_ids = train_test_split(
        sub["id"],
        test_size=VAL_SIZE / (1 - TEST_SIZE),
        stratify=sub["label_3"],
        random_state=seed,
    )
    out = pd.concat([
        pd.DataFrame({"id": train_ids, "split": "train"}),
        pd.DataFrame({"id": val_ids, "split": "val"}),
        pd.DataFrame({"id": test_ids, "split": "test"}),
    ])
    return out.sort_values("id").reset_index(drop=True)


def load_split(name: str) -> pd.DataFrame:
    """Return the rows of mendeley_clean.csv that belong to 'train', 'val' or 'test'."""
    df = pd.read_csv(CLEAN_PATH)
    splits = pd.read_csv(SPLITS_PATH)
    return df.merge(splits, on="id").query("split == @name").drop(columns="split")


if __name__ == "__main__":
    data = pd.read_csv(CLEAN_PATH)
    splits = make_splits(data)
    splits.to_csv(SPLITS_PATH, index=False)

    merged = data.merge(splits, on="id")
    summary = merged.groupby("split").agg(
        n=("id", "size"),
        scams=("label_bin", "sum"),
        scam_share=("label_bin", "mean"),
    ).round(3)
    print(summary.loc[["train", "val", "test"]])
    print(f"\nWritten: {SPLITS_PATH}")