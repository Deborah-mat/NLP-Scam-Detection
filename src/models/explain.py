"""Readable view of the TF-IDF + Logistic Regression baseline, used by the web demo.

The baseline is retrained in a few seconds from data/processed/ (same settings as the notebook), so no extra file is needed.
Its word weights are easy to read: a positive weight pushes a message towards "scam".
"""
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from src.models.baseline import predict_proba, train_baseline


def choose_threshold(y_true, probabilities):
    # Cut-off with the best F1 on the VALIDATION set (same rule as the notebook).
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    f1_values = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-9, None)
    return float(thresholds[int(np.argmax(f1_values))])


def load_baseline(clean_csv, splits_csv):
    # Returns (vectorizer, model, threshold). Train rows fit the model, validation rows pick the threshold.
    data = pd.read_csv(clean_csv).merge(pd.read_csv(splits_csv), on="id")
    train, val = data[data["split"] == "train"], data[data["split"] == "val"]
    vectorizer, model = train_baseline(train["text"], train["label_bin"])
    threshold = choose_threshold(val["label_bin"], predict_proba(vectorizer, model, val["text"]))
    return vectorizer, model, threshold


def feature_contributions(text, vectorizer, model):
    # [(feature, weight x tf-idf value)] for the words / word pairs found in the message, strongest first.
    vector = vectorizer.transform([text])
    names = vectorizer.get_feature_names_out()
    contributions = [(names[j], float(model.coef_[0][j] * vector[0, j])) for j in vector.nonzero()[1]]
    return sorted(contributions, key=lambda item: abs(item[1]), reverse=True)


def word_weights(text, vectorizer, model):
    # Per word of the message: contribution of the single word (unigram), 0 for words the baseline does not know.
    single = {name: value for name, value in feature_contributions(text, vectorizer, model) if " " not in name}
    analyzer = vectorizer.build_analyzer()
    seen, result = set(), []
    for token in text.split():
        words = [w for w in analyzer(token) if " " not in w]
        word = words[0] if words else token.lower()
        result.append((token, single.get(word, 0.0) if word not in seen else 0.0))
        seen.add(word)
    return result


# ----------------------------------------------------------------------------------------------
# Detailed analysis of one message (used by the "Analyse" page of the web demo)
# ----------------------------------------------------------------------------------------------
import re  # noqa: E402

import torch  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402

from src.data.encode import PAD, UNK, clean_text, tokenize  # noqa: E402

URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+|\b[\w-]+\.(?:com|co|uk|net|org|info|biz|xyz|top|ly)\b\S*)", re.I)
PHONE_PATTERN = re.compile(r"(?<![\w.])\+?\d[\d\s().-]{6,}\d(?![\w.])")
MONEY_PATTERN = re.compile(r"(?:[£$€]\s?\d[\d,.]*|\b\d[\d,.]*\s?(?:p|gbp|usd|eur|pounds?|dollars?|euros?)\b)", re.I)


def load_char_svm(clean_csv, splits_csv):
    # Character n-gram TF-IDF + linear SVM; C and the threshold are chosen on the VALIDATION set (as in extra_analyses).
    data = pd.read_csv(clean_csv).merge(pd.read_csv(splits_csv), on="id")
    train, val = data[data["split"] == "train"], data[data["split"] == "val"]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, lowercase=True)
    x_train = vectorizer.fit_transform(train["text"])
    x_val = vectorizer.transform(val["text"])
    best = None
    for c in (0.1, 0.3, 1.0, 3.0):
        svm = LinearSVC(C=c, class_weight="balanced", random_state=42).fit(x_train, train["label_bin"])
        scores = svm.decision_function(x_val)
        threshold = choose_threshold(val["label_bin"], scores)
        f1 = f1_score(val["label_bin"], (scores >= threshold).astype(int))
        if best is None or f1 > best[0]:
            best = (f1, svm, threshold)
    return vectorizer, best[1], best[2]


def message_features(text):
    # Simple facts that can be read in the message itself.
    letters = [ch for ch in text if ch.isalpha()]
    digits = [ch for ch in text if ch.isdigit()]
    return {
        "urls": [m.group(0) for m in URL_PATTERN.finditer(text)],
        "phones": [m.group(0).strip() for m in PHONE_PATTERN.finditer(text)],
        "money": [m.group(0) for m in MONEY_PATTERN.finditer(text)],
        "n_tokens": len(tokenize(text)),
        "uppercase_share": (sum(ch.isupper() for ch in letters) / len(letters)) if letters else 0.0,
        "digit_share": len(digits) / max(1, len(text.replace(" ", ""))),
        "exclamations": text.count("!"),
    }


def class_statistics(clean_csv, splits_csv):
    # What the TRAINING messages say about scams and legitimate messages (recomputed, nothing typed by hand).
    data = pd.read_csv(clean_csv).merge(pd.read_csv(splits_csv), on="id")
    train = data[data["split"] == "train"].reset_index(drop=True)
    features = [message_features(t) for t in train["text"]]
    train["has_url_rule"] = [int(bool(f["urls"])) for f in features]
    train["has_phone_rule"] = [int(bool(f["phones"])) for f in features]
    train["has_money"] = [int(bool(f["money"])) for f in features]
    train["upper"] = [f["uppercase_share"] for f in features]
    train["digits"] = [f["digit_share"] for f in features]
    train["n_tokens"] = [f["n_tokens"] for f in features]
    train["exclam"] = [int(f["exclamations"] > 0) for f in features]

    scam, legit = train[train["label_bin"] == 1], train[train["label_bin"] == 0]

    def rate(column):
        return {"scam": float(scam[column].mean()), "legit": float(legit[column].mean())}

    # Number of messages containing each word, per class (a word counted once per message)
    doc_freq = {"scam": {}, "legit": {}}
    for text, label in zip(train["text"], train["label_bin"]):
        side = doc_freq["scam" if label == 1 else "legit"]
        for word in set(tokenize(text)):
            side[word] = side.get(word, 0) + 1
    return {"n_scam": len(scam), "n_legit": len(legit), "url": rate("has_url_rule"), "phone": rate("has_phone_rule"),
            "money": rate("has_money"), "exclamation": rate("exclam"),
            "uppercase_mean": rate("upper"), "digit_mean": rate("digits"),
            "tokens_median": {"scam": float(scam["n_tokens"].median()), "legit": float(legit["n_tokens"].median())},
            "doc_freq": doc_freq}


def word_table(text, vectorizer, logreg, stats):
    # One row per distinct word: weight in the baseline and how often the word occurs in scams / legitimate messages.
    contributions = {name: value for name, value in feature_contributions(text, vectorizer, logreg) if " " not in name}
    analyzer = vectorizer.build_analyzer()
    rows, seen = [], set()
    for token in tokenize(text):
        if token in seen or not re.search(r"\w", token):
            continue
        seen.add(token)
        words = analyzer(token)
        key = words[0] if words else token
        in_scam = stats["doc_freq"]["scam"].get(token, 0)
        in_legit = stats["doc_freq"]["legit"].get(token, 0)
        rows.append({"word": token, "weight": contributions.get(key, 0.0),
                     "in_scams_pct": 100 * in_scam / stats["n_scam"], "in_legit_pct": 100 * in_legit / stats["n_legit"],
                     "scam_count": in_scam, "legit_count": in_legit})
    return sorted(rows, key=lambda row: abs(row["weight"]), reverse=True)


def pipeline_trace(text, model, vocab, max_len):
    # Every step the network applies to a message, with the real values (shown in the "Analyse" page).
    cleaned = clean_text(text)
    lowered = cleaned.lower()
    tokens = tokenize(text)
    kept = tokens[:max_len]
    index_of = {i: w for w, i in vocab.items()}
    ids = [vocab.get(token, UNK) for token in kept]
    length = max(1, len(ids))
    padded = ids + [PAD] * (max_len - len(ids))
    with torch.no_grad():
        embeddings = model.embedding(torch.tensor([padded]))
        logit = float(model(torch.tensor([padded]), torch.tensor([length])).item())
    first_vector = embeddings[0, 0, :6].tolist() if kept else []
    return {"original": text, "cleaned": cleaned, "lowered": lowered, "tokens": tokens, "kept": kept,
            "truncated": len(tokens) > max_len, "ids": ids, "unknown": [t for t, i in zip(kept, ids) if i == UNK],
            "known_count": sum(1 for i in ids if i != UNK), "length": length, "padding": max_len - len(ids),
            "max_len": max_len, "vocab_size": len(vocab), "emb_dim": model.embedding.embedding_dim,
            "hidden": model.lstm.hidden_size, "bidirectional": model.bidirectional,
            "first_word_vector": [round(v, 3) for v in first_vector], "logit": logit,
            "decoded": [index_of.get(i, "?") for i in ids]}


def risk_level(votes):
    # Risk label from the agreement of the models (not a calibrated probability).
    n_scam = sum(1 for _, says_scam in votes if says_scam)
    if n_scam == len(votes):
        return "high", "Risque élevé", "Tous les modèles classent ce message comme une arnaque."
    if n_scam == 0:
        return "low", "Risque faible", "Aucun modèle ne classe ce message comme une arnaque."
    return "medium", "Risque moyen", "Les modèles ne sont pas d'accord : méfiance, vérifier par un autre canal."


ADVICE = {
    "high": ["Ne cliquez sur aucun lien et ne rappelez pas le numéro.",
             "Ne donnez ni mot de passe, ni code reçu, ni coordonnées bancaires.",
             "Vérifiez auprès de l'organisme en ouvrant vous-même son site ou son application.",
             "En France, un SMS frauduleux peut être signalé au 33700 (service gratuit)."],
    "medium": ["Ne répondez pas tout de suite et ne cliquez pas sur les liens.",
               "Contactez l'expéditeur supposé par un canal que vous connaissez déjà.",
               "En cas de doute, signalez le message au 33700 (France)."],
    "low": ["Rien de suspect d'après les modèles, mais restez attentif aux demandes d'argent ou d'informations.",
            "Un modèle peut se tromper : il a été entraîné sur des SMS en anglais d'un seul jeu de données."],
}
