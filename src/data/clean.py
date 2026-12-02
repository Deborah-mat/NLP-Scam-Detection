"""Step 1: audit and cleaning of the Mendeley SMS phishing dataset.

Usage (from the repository root):
    python -m src.data.clean
Input  : data/raw/dataset_mendeley.csv   (never modified)
Outputs: data/processed/mendeley_clean.csv
         data/processed/cleaning_log.csv   (log of cleaning operations)
"""
import re
from pathlib import Path

import pandas as pd

RAW_PATH = Path("data/raw/dataset_mendeley.csv")
OUT_PATH = Path("data/processed/mendeley_clean.csv")
LOG_PATH = Path("data/processed/cleaning_log.csv")

REPLACEMENT_CHAR = "\ufffd"  # the "�" character, lost in the original file encoding


def fix_replacement_char(text: str) -> str:
    """Replace the "�" character with a plausible value (heuristic).

    - before a digit: "£" (e.g. �305.96 -> £305.96)
    - between two letters: apostrophe (e.g. It�s -> It's)
    - otherwise: a space
    """
    text = re.sub(REPLACEMENT_CHAR + r"(?=\d)", "£", text)
    text = re.sub(r"(?<=[A-Za-z])" + REPLACEMENT_CHAR + r"(?=[A-Za-z])", "'", text)
    return text.replace(REPLACEMENT_CHAR, " ")


def normalize_spaces(text: str) -> str:
    """Collapse tabs and repeated spaces into one space and strip the ends."""
    return re.sub(r"\s+", " ", text).strip()


def clean(raw_path: Path = RAW_PATH):
    log = []

    def record(step: str, n_rows: int, detail: str = ""):
        log.append({"etape": step, "lignes": n_rows, "detail": detail})

    df = pd.read_csv(raw_path)
    record("fichier brut", len(df))

    # 1) Labels: lowercase + sanity check
    df["label_3"] = df["LABEL"].str.strip().str.lower()
    assert set(df["label_3"]) == {"ham", "spam", "smishing"}, set(df["label_3"])
    record("étiquettes normalisées", len(df), str(df["label_3"].value_counts().to_dict()))

    # 2) Encoding issues and whitespace
    n_bad = int(df["TEXT"].str.contains(REPLACEMENT_CHAR).sum())
    df["text"] = df["TEXT"].map(fix_replacement_char).map(normalize_spaces)
    record("caractère � corrigé", len(df), f"{n_bad} messages concernés")

    # 3) Drop empty texts, if any
    df = df[df["text"].str.len() > 0]
    record("textes vides retirés", len(df))

    # 4) Contradictory labels.
    #    Binary task (scam vs legitimate): drop the whole group of conflicting rows.
    #    3-class task (spam vs smishing): keep one copy and flag it as `ambiguous_3`,
    #    because the spam/smishing boundary is subjective.
    df["label_bin"] = (df["label_3"] != "ham").astype(int)
    key = df["text"].str.lower()
    conflict_bin = df.groupby(key)["label_bin"].transform("nunique") > 1
    n_conf = int(conflict_bin.sum())
    df = df[~conflict_bin]
    record("contradictions binaires retirées", len(df), f"{n_conf} lignes")

    key = df["text"].str.lower()
    df["ambiguous_3"] = (df.groupby(key)["label_3"].transform("nunique") > 1).astype(int)

    # 5) Exact duplicates (case-insensitive): keep the first occurrence
    n_dup = int(key.duplicated().sum())
    df = df[~key.duplicated()]
    record("doublons retirés", len(df),
           f"{n_dup} lignes ; {int(df['ambiguous_3'].sum())} textes spam/smishing ambigus")

    # 6) Final columns
    for col in ["URL", "EMAIL", "PHONE"]:
        df["has_" + col.lower()] = (df[col].str.strip().str.lower() == "yes").astype(int)
    df = df.reset_index(drop=True)
    df.insert(0, "id", df.index)
    df = df[["id", "text", "label_3", "label_bin", "ambiguous_3",
             "has_url", "has_email", "has_phone"]]
    record("fichier final", len(df), str(df["label_3"].value_counts().to_dict()))

    return df, pd.DataFrame(log)


if __name__ == "__main__":
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean_df, log_df = clean()
    clean_df.to_csv(OUT_PATH, index=False)
    log_df.to_csv(LOG_PATH, index=False)
    print(log_df.to_string(index=False))
    print(f"\nWritten: {OUT_PATH} ({len(clean_df)} rows)")