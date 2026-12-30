"""Complementary analyses on the held-out test set (nothing here is used to choose a model or a setting).

Usage (from the repository root, after `python -m src.data.clean` and `python -m src.data.split`):
    python -m src.analysis.extra_analyses

Writes to reports/ :
    results_binary_confusion.csv  confusion matrix, F1 per class and macro-F1 (binary task)
    results_cost.csv              inference time, model size, interpretability
    results_prevalence.csv        precision expected if scams were 1 %, 5 % ... of the messages
    results_near_duplicates.csv   recall on test scams with / without a close neighbour in train
    results_char_svm.csv          extra baseline: character n-gram TF-IDF + linear SVM
    results_char_svm_mcnemar.csv  exact McNemar test: char SVM against each other model
    results_smishtank_recall.csv  recall of every model on Smishtank (only if data/raw/smishtank.csv exists)
The neural network rows need models/final_model.pt (saved by the notebook); without it only the baselines are scored.
"""
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.svm import LinearSVC

from src.data.encode import encode_text
from src.models.baseline import predict_proba, train_baseline
from src.models.explain import choose_threshold
from src.models.predict import load_model

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
MODEL_PATH = ROOT / "models" / "final_model.pt"


def load_splits():
    data = pd.read_csv(ROOT / "data/processed/mendeley_clean.csv").merge(
        pd.read_csv(ROOT / "data/processed/splits.csv"), on="id")
    return tuple(data[data["split"] == name].reset_index(drop=True) for name in ("train", "val", "test"))


def binary_report(y_true, y_pred):
    # Confusion matrix and F1 for each class (scam = 1, legitimate = 0) and their average (macro-F1).
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    f1_scam = f1_score(y_true, y_pred, pos_label=1)
    f1_legit = f1_score(y_true, y_pred, pos_label=0)
    return {"TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "precision_scam": precision_score(y_true, y_pred, zero_division=0),
            "recall_scam": recall_score(y_true, y_pred),
            "F1_scam": f1_scam, "F1_legit": f1_legit, "macro_F1": (f1_scam + f1_legit) / 2}


def expected_precision(recall, false_alarm_rate, prevalence):
    # Precision if scams were only `prevalence` of the messages, keeping the same recall and false-alarm rate.
    caught = recall * prevalence
    false_alarms = false_alarm_rate * (1 - prevalence)
    return caught / (caught + false_alarms)


def network_scores(model, vocab, max_len, texts):
    ids, lengths = zip(*(encode_text(t, vocab, max_len) for t in texts))
    with torch.no_grad():
        logits = model(torch.tensor(ids), torch.tensor(lengths)).squeeze(1)
    return torch.sigmoid(logits).numpy()


def main():
    REPORTS.mkdir(exist_ok=True)
    train, val, test = load_splits()
    y_test = test["label_bin"].values

    # ---------- models: (name, scoring function on a list of texts, threshold) ----------
    vectorizer, logreg = train_baseline(train["text"], train["label_bin"])
    score_lr = lambda texts: predict_proba(vectorizer, logreg, texts)
    models = {"TF-IDF + LR": (score_lr, choose_threshold(val["label_bin"], score_lr(val["text"])))}

    network = None
    if MODEL_PATH.exists():
        net, vocab, net_threshold, max_len = load_model(MODEL_PATH)
        name = "BiLSTM" if net.bidirectional else "LSTM"
        network = (name, net, vocab, net_threshold, max_len)
        models[name + " (final_model.pt)"] = (lambda texts: network_scores(net, vocab, max_len, list(texts)), net_threshold)
    else:
        print("models/final_model.pt not found: only the baselines are scored.")

    scores = {name: np.asarray(fn(test["text"])) for name, (fn, _) in models.items()}
    predictions = {name: (scores[name] >= models[name][1]).astype(int) for name in models}

    # ---------- 1) binary confusion matrix, F1 per class, macro-F1 ----------
    rows = []
    for name in models:
        row = {"model": name, "threshold": round(models[name][1], 4), **binary_report(y_test, predictions[name])}
        row["PR_AUC"] = average_precision_score(y_test, scores[name])
        rows.append(row)
    confusion = pd.DataFrame(rows).round(4)
    confusion.to_csv(REPORTS / "results_binary_confusion.csv", index=False)

    # ---------- 2) cost: inference time for the whole test set, model size ----------
    cost_rows = []
    for name, (fn, _) in models.items():
        times = []
        for _ in range(3):
            start = time.perf_counter()
            fn(test["text"])
            times.append(time.perf_counter() - start)
        if name.startswith("TF-IDF"):
            size_kb = len(pickle.dumps((vectorizer, logreg))) / 1024
            parameters = int(logreg.coef_.size + 1)
            readable = "high: one weight per word, readable"
        else:
            size_kb = MODEL_PATH.stat().st_size / 1024
            parameters = sum(p.numel() for p in network[1].parameters())
            readable = "low: needs an explanation method"
        cost_rows.append({"model": name, "inference_seconds_for_test_set": round(float(np.median(times)), 3),
                          "messages": len(test), "size_kb": round(size_kb), "parameters": parameters,
                          "interpretability": readable})
    pd.DataFrame(cost_rows).to_csv(REPORTS / "results_cost.csv", index=False)

    # ---------- 3) precision when scams are rarer than in the dataset ----------
    legit = y_test == 0
    prevalence_rows = []
    for name in models:
        recall = recall_score(y_test, predictions[name])
        false_alarm_rate = float(predictions[name][legit].mean())
        for prevalence in (0.171, 0.05, 0.01):
            prevalence_rows.append({"model": name, "recall": round(recall, 4),
                                    "false_alarm_rate": round(false_alarm_rate, 4), "scam_share": prevalence,
                                    "expected_precision": round(expected_precision(recall, false_alarm_rate, prevalence), 3)})
    pd.DataFrame(prevalence_rows).to_csv(REPORTS / "results_prevalence.csv", index=False)

    # ---------- 4) near-duplicates: does the recall hold on scams with no close neighbour in train? ----------
    near = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=1, sublinear_tf=True).fit(train["text"])
    similarity = (near.transform(test["text"]) @ near.transform(train["text"]).T).max(axis=1).toarray().ravel()
    scam = y_test == 1
    dup_rows = []
    for cut in (0.6, 0.8, 0.9):
        close, far = scam & (similarity >= cut), scam & (similarity < cut)
        for name in models:
            dup_rows.append({"model": name, "cosine_cutoff": cut,
                             "scams_with_close_neighbour": int(close.sum()),
                             "recall_close": round(float(predictions[name][close].mean()), 4) if close.any() else None,
                             "scams_without": int(far.sum()),
                             "recall_without": round(float(predictions[name][far].mean()), 4) if far.any() else None})
    pd.DataFrame(dup_rows).to_csv(REPORTS / "results_near_duplicates.csv", index=False)

    # ---------- 5) extra baseline: character n-grams + linear SVM (C chosen on validation) ----------
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, lowercase=True)
    x_train = char.fit_transform(train["text"])
    best = None
    for c in (0.1, 0.3, 1.0, 3.0):
        svm = LinearSVC(C=c, class_weight="balanced", random_state=42).fit(x_train, train["label_bin"])
        val_scores = svm.decision_function(char.transform(val["text"]))
        f1 = f1_score(val["label_bin"], (val_scores >= choose_threshold(val["label_bin"], val_scores)).astype(int))
        if best is None or f1 > best[0]:
            best = (f1, c, svm, choose_threshold(val["label_bin"], val_scores))
    _, c, svm, svm_threshold = best
    svm_scores = svm.decision_function(char.transform(test["text"]))
    svm_row = {"model": f"char TF-IDF + linear SVM (C={c})", "threshold": round(svm_threshold, 4),
               **binary_report(y_test, (svm_scores >= svm_threshold).astype(int)),
               "PR_AUC": average_precision_score(y_test, svm_scores)}
    pd.DataFrame([svm_row]).round(4).to_csv(REPORTS / "results_char_svm.csv", index=False)

    # exact McNemar test: among the messages where the two models disagree, who is right?
    svm_pred = (svm_scores >= svm_threshold).astype(int)
    mc_rows = []
    for name in models:
        svm_only = int(((svm_pred == y_test) & (predictions[name] != y_test)).sum())
        other_only = int(((svm_pred != y_test) & (predictions[name] == y_test)).sum())
        p_value = binomtest(svm_only, svm_only + other_only, 0.5).pvalue if svm_only + other_only else 1.0
        mc_rows.append({"compared_with": name, "only_svm_right": svm_only, "only_other_right": other_only,
                        "p_value": round(float(p_value), 4)})
    pd.DataFrame(mc_rows).to_csv(REPORTS / "results_char_svm_mcnemar.csv", index=False)

    # ---------- 6) external test (optional): recall on Smishtank, same filtering as notebook part 11.2 ----------
    smishtank_path = ROOT / "data/raw/smishtank.csv"
    if smishtank_path.exists():
        smish = pd.read_csv(smishtank_path)
        smish["text"] = smish["MainText"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
        smish = smish.drop_duplicates(subset="text")
        seen = set(train["text"].str.lower().str.strip())
        smish = smish[~smish["text"].str.lower().isin(seen)].reset_index(drop=True)
        external = []
        for name, (fn, threshold) in models.items():
            external.append({"model": name, "messages": len(smish),
                             "recall": round(float((np.asarray(fn(smish["text"])) >= threshold).mean()), 4)})
        svm_external = svm.decision_function(char.transform(smish["text"]))
        external.append({"model": svm_row["model"], "messages": len(smish),
                         "recall": round(float((svm_external >= svm_threshold).mean()), 4)})
        pd.DataFrame(external).to_csv(REPORTS / "results_smishtank_recall.csv", index=False)
        print("\nSmishtank recall:\n", pd.DataFrame(external).to_string(index=False))
    else:
        print("\ndata/raw/smishtank.csv not found: external test skipped.")

    pd.set_option("display.width", 200, "display.max_columns", 20)
    print("\nBinary report (test set):\n", confusion.to_string(index=False))
    print("\nChar SVM:\n", pd.DataFrame([svm_row]).round(4).to_string(index=False))
    print("\nMcNemar, char SVM vs others:\n", pd.DataFrame(mc_rows).to_string(index=False))
    print("\nCost:\n", pd.DataFrame(cost_rows).to_string(index=False))
    print("\nExpected precision at lower scam share:\n", pd.DataFrame(prevalence_rows).to_string(index=False))
    print("\nNear-duplicates:\n", pd.DataFrame(dup_rows).to_string(index=False))


if __name__ == "__main__":
    main()
