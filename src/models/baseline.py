from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


def train_baseline(train_texts, y_train, seed=42):
    # TF-IDF turns each message into numbers; the regression learns from them.
    vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2),
                                 min_df=2, sublinear_tf=True)
    X_train = vectorizer.fit_transform(train_texts)      # vocabulary from TRAIN only
    model = LogisticRegression(max_iter=2000, class_weight="balanced",
                               C=3.0, random_state=seed)
    model.fit(X_train, y_train)
    return vectorizer, model


def predict_proba(vectorizer, model, texts):
    # Probability that each message is a scam (column 1 = "scam").
    return model.predict_proba(vectorizer.transform(texts))[:, 1]