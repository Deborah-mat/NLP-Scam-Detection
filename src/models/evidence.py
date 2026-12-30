"""Evidence file for one detection: WHY a message is (or is not) flagged as a scam.

The explanations follow methods used in the research literature instead of ad-hoc rules:

1. Weight of evidence of each cue (URL, phone number, money, persuasion vocabulary, ...):
   likelihood ratio P(cue | scam) / P(cue | legitimate) estimated on the TRAIN messages, expressed in bits
   (Good, 1950; the same quantity a Naive Bayes spam filter adds up, Sahami et al., 1998) and graded with the
   Jeffreys / Kass & Raftery (1995) scale.
2. Discriminating words: weighted log-odds ratio with an informative Dirichlet prior and its z-score
   (Monroe, Colaresi & Quinn, 2008, "Fightin' Words").
3. Exact decomposition of the TF-IDF + logistic regression score: for a linear model the explanation is the model itself,
   score = intercept + sum(weight x tf-idf) (this is what LIME approximates for other models, Ribeiro et al., 2016).
4. Persuasion tactics (urgency / scarcity, reward, authority, threat, call to action), after Cialdini's principles of
   influence as applied to phishing by Akbar (2014) and Ferreira, Coventry & Lenzini (2015). The word lists are ours;
   how often each tactic really occurs in scams and in legitimate messages is MEASURED on the train set.
5. Nearest training messages (explanation by example) and warnings when the message is outside the training domain.
"""
import math
import re

import numpy as np
import pandas as pd

from src.data.encode import tokenize
from src.models.explain import message_features

EMAIL_PATTERN = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
ALPHA0 = 500.0          # total weight of the Dirichlet prior (hyper-parameter of the log-odds method)
Z_LIMIT = 1.96          # |z| above this: the difference between classes is unlikely to be chance (5 % level)
MIN_RATIO = 2.0         # and the word must be at least twice as frequent (smoothed) on one side: statistical AND practical weight
# Function words are kept in the tables but not quoted in the written summary (they say little to a reader).
FUNCTION_WORDS = {"to", "the", "a", "an", "and", "of", "in", "is", "it", "on", "at", "for", "be", "has", "have", "been", "will",
                  "are", "was", "this", "that", "with", "you", "your"}
LONG_MESSAGE = 25       # tokens
CAPS_SHARE = 0.20       # share of capital letters

# Persuasion vocabulary (English, as the messages). Hand-written; the frequencies are measured, not assumed.
LEXICON = {
    "urgency": {"urgent", "urgently", "immediately", "expires", "expire", "expiry", "expiring", "hurry", "limited",
                "final", "deadline", "quickly", "asap", "last", "hours", "within"},
    "reward": {"win", "won", "winner", "prize", "free", "claim", "award", "awarded", "cash", "reward", "voucher",
               "congratulations", "selected", "bonus", "gift", "guaranteed", "offer"},
    "authority": {"bank", "account", "hmrc", "police", "security", "paypal", "amazon", "apple", "microsoft", "royal",
                  "mail", "dpd", "hermes", "evri", "customer", "service", "official", "council", "tax", "nhs",
                  "vodafone", "barclays", "lloyds", "halifax", "hsbc", "santander", "netflix", "dhl", "ups"},
    "threat": {"suspended", "locked", "blocked", "closed", "restricted", "unusual", "unauthorised", "unauthorized",
               "fraud", "fraudulent", "suspicious", "penalty", "fine", "legal", "arrest", "cancelled", "disabled",
               "compromised", "terminated"},
    "action": {"click", "call", "text", "txt", "reply", "confirm", "verify", "update", "pay", "login", "log", "visit",
               "send", "press", "stop"},
}

# key -> (French label when present, family, why it matters, French label when absent)
SIGNALS = {
    "url": ("Un lien (URL)", "Structure", "Un lien invite à quitter le SMS vers un site que l'expéditeur contrôle.", "Aucun lien"),
    "phone": ("Un numéro de téléphone", "Structure", "Un numéro à rappeler peut cacher un service surtaxé ou un faux support.",
              "Aucun numéro de téléphone"),
    "email": ("Une adresse e-mail", "Structure", "Une adresse e-mail dans un SMS fait répondre hors du canal habituel.", "Aucune adresse e-mail"),
    "money": ("Un montant d'argent", "Structure", "Un gain, des frais ou un solde : l'argent est le moteur de la plupart des arnaques.",
              "Aucun montant d'argent"),
    "exclamation": ("Un point d'exclamation", "Structure", "La ponctuation expressive est typique des messages promotionnels.",
                    "Aucun point d'exclamation"),
    "caps": ("Majuscules abondantes (≥ 20 % des lettres)", "Structure", "Les majuscules servent à attirer l'attention et à créer l'urgence.",
             "Peu de majuscules"),
    "long": (f"Message long (≥ {LONG_MESSAGE} mots)", "Structure", "Les arnaques doivent expliquer une offre ou une menace : elles sont plus longues.",
             "Message court"),
    "urgency": ("Vocabulaire d'urgence ou de rareté", "Persuasion", "Principe de rareté : agir vite, sinon l'occasion disparaît.",
                "Aucun vocabulaire d'urgence"),
    "reward": ("Vocabulaire de gain ou de cadeau", "Persuasion", "Principe de réciprocité et appât du gain : quelque chose est offert.",
               "Aucun vocabulaire de gain"),
    "authority": ("Référence à une institution", "Persuasion",
                  "Principe d'autorité : le message se fait passer pour une banque, un transporteur, l'administration.",
                  "Aucune référence à une institution"),
    "threat": ("Vocabulaire de menace", "Persuasion", "Peur d'une perte : compte bloqué, amende, annulation.", "Aucun vocabulaire de menace"),
    "action": ("Demande d'action immédiate", "Persuasion", "Le message demande de cliquer, appeler, répondre ou payer.",
               "Aucune demande d'action"),
}


def message_signals(text):
    """{signal key: list of matched items} for the signals found in the message (empty list = absent)."""
    f = message_features(text)
    tokens = set(tokenize(text))
    found = {
        "url": f["urls"], "phone": f["phones"], "email": EMAIL_PATTERN.findall(text), "money": f["money"],
        "exclamation": ["!"] * f["exclamations"],
        "caps": [f"{f['uppercase_share']:.0%}".replace("%", " %")] if f["uppercase_share"] >= CAPS_SHARE else [],
        "long": [f"{f['n_tokens']} mots"] if f["n_tokens"] >= LONG_MESSAGE else [],
    }
    for key, words in LEXICON.items():
        found[key] = sorted(tokens & words)
    return found


def evidence_statistics(clean_csv, splits_csv, vectorizer):
    """Everything measured on the TRAIN messages (nothing typed by hand). `vectorizer` = the fitted TF-IDF of the baseline."""
    data = pd.read_csv(clean_csv).merge(pd.read_csv(splits_csv), on="id")
    train = data[data["split"] == "train"].reset_index(drop=True)
    labels = train["label_bin"].to_numpy()
    n_scam, n_legit = int((labels == 1).sum()), int((labels == 0).sum())

    signal_counts = {key: {"scam": 0, "legit": 0} for key in SIGNALS}
    tokens_scam, tokens_legit, docs_scam, docs_legit = {}, {}, {}, {}
    for text, label in zip(train["text"], labels):
        side = "scam" if label == 1 else "legit"
        for key, matched in message_signals(text).items():
            if matched:
                signal_counts[key][side] += 1
        tokens = [t for t in tokenize(text) if re.search(r"\w", t)]
        token_counter = tokens_scam if label == 1 else tokens_legit
        doc_counter = docs_scam if label == 1 else docs_legit
        for token in tokens:
            token_counter[token] = token_counter.get(token, 0) + 1
        for token in set(tokens):
            doc_counter[token] = doc_counter.get(token, 0) + 1

    return {"n_scam": n_scam, "n_legit": n_legit, "signal_counts": signal_counts,
            "tokens_scam": tokens_scam, "tokens_legit": tokens_legit, "docs_scam": docs_scam, "docs_legit": docs_legit,
            "n_tokens_scam": sum(tokens_scam.values()), "n_tokens_legit": sum(tokens_legit.values()),
            "train_texts": train["text"].tolist(), "train_labels": labels,
            "train_matrix": vectorizer.transform(train["text"])}


# ------------------------------------------------------------------ 1. weight of evidence
def strength(bits):
    """Verbal scale of Jeffreys / Kass & Raftery (1995) on the likelihood ratio (3, 20 and 150 correspond to 1.6, 4.3, 7.2 bits)."""
    size = abs(bits)
    if size < math.log2(3):
        return "faible"
    if size < math.log2(20):
        return "modérée"
    if size < math.log2(150):
        return "forte"
    return "très forte"


def signal_evidence(text, stats):
    """One row per signal: how often it occurs in scams / legitimate train messages and what its presence (or absence) weighs."""
    found = message_signals(text)
    rows = []
    for key, (label, family, why, absent_label) in SIGNALS.items():
        n_s, n_l = stats["signal_counts"][key]["scam"], stats["signal_counts"][key]["legit"]
        p_s = (n_s + 0.5) / (stats["n_scam"] + 1)      # +0.5: Haldane-Anscombe correction, avoids a ratio of 0 or infinity
        p_l = (n_l + 0.5) / (stats["n_legit"] + 1)
        present = bool(found[key])
        ratio = p_s / p_l if present else (1 - p_s) / (1 - p_l)
        bits = math.log2(ratio)
        rows.append({"key": key, "label": label, "absent_label": absent_label, "family": family, "why": why,
                     "present": present, "matched": found[key],
                     "pct_scam": 100 * n_s / stats["n_scam"], "pct_legit": 100 * n_l / stats["n_legit"],
                     "n_scam": n_s, "n_legit": n_l, "ratio": ratio, "bits": bits, "strength": strength(bits),
                     "direction": "scam" if bits >= 0.5 else "legit" if bits <= -0.5 else "neutral"})
    return rows


def balance(rows, stats):
    """Prior log-odds + sum of the weights of evidence, in bits (Naive-Bayes style). The cues are NOT independent, so the total is
    used to compare the two sides, never converted into a probability."""
    prior = math.log2(stats["n_scam"] / stats["n_legit"])
    return {"prior_bits": prior, "scam_bits": sum(r["bits"] for r in rows if r["bits"] > 0),
            "legit_bits": sum(r["bits"] for r in rows if r["bits"] < 0),
            "total_bits": prior + sum(r["bits"] for r in rows)}


# ------------------------------------------------------------------ 2. discriminating words (Monroe et al., 2008)
def word_log_odds(word, stats, alpha0=ALPHA0):
    """(log-odds ratio scam vs legit, z-score) with an informative Dirichlet prior; None for a word never seen in training."""
    y_s, y_l = stats["tokens_scam"].get(word, 0), stats["tokens_legit"].get(word, 0)
    if y_s + y_l == 0:
        return None
    n_s, n_l = stats["n_tokens_scam"], stats["n_tokens_legit"]
    alpha = alpha0 * (y_s + y_l) / (n_s + n_l)          # the prior follows the word's frequency in the whole corpus
    delta = math.log((y_s + alpha) / (n_s + alpha0 - y_s - alpha)) - math.log((y_l + alpha) / (n_l + alpha0 - y_l - alpha))
    variance = 1 / (y_s + alpha) + 1 / (y_l + alpha)
    return delta, delta / math.sqrt(variance)


def discriminating_words(text, stats):
    rows, seen = [], set()
    for token in tokenize(text):
        if token in seen or not re.search(r"\w", token):
            continue
        seen.add(token)
        result = word_log_odds(token, stats)
        d_s, d_l = stats["docs_scam"].get(token, 0), stats["docs_legit"].get(token, 0)
        rows.append({"word": token, "known": result is not None, "log_odds": result[0] if result else 0.0,
                     "z": result[1] if result else 0.0, "docs_scam": d_s, "docs_legit": d_l,
                     "pct_scam": 100 * d_s / stats["n_scam"], "pct_legit": 100 * d_l / stats["n_legit"],
                     "per_1000_scam": 1000 * stats["tokens_scam"].get(token, 0) / stats["n_tokens_scam"],
                     "per_1000_legit": 1000 * stats["tokens_legit"].get(token, 0) / stats["n_tokens_legit"],
                     "reliable": bool(result) and abs(result[1]) >= Z_LIMIT and math.exp(abs(result[0])) >= MIN_RATIO})
    return sorted(rows, key=lambda row: abs(row["z"]), reverse=True)


# ------------------------------------------------------------------ 3. exact decomposition of the baseline score
def score_breakdown(text, vectorizer, logreg, threshold):
    """score = intercept + sum(weight x tf-idf). The sum is exact: it equals logreg.decision_function."""
    vector = vectorizer.transform([text])
    names = vectorizer.get_feature_names_out()
    parts = [(names[j], float(logreg.coef_[0][j] * vector[0, j])) for j in vector.nonzero()[1]]
    parts.sort(key=lambda item: abs(item[1]), reverse=True)
    intercept = float(logreg.intercept_[0])
    score = intercept + sum(value for _, value in parts)
    limit = math.log(threshold / (1 - threshold))
    return {"parts": parts, "intercept": intercept, "score": score, "threshold_score": limit, "margin": score - limit,
            "positive": sum(v for _, v in parts if v > 0), "negative": sum(v for _, v in parts if v < 0)}


# ------------------------------------------------------------------ 5. neighbours and reliability
def nearest_messages(text, vectorizer, stats, k=3):
    """The k TRAIN messages most similar to the message (cosine similarity on TF-IDF vectors, which are L2-normalised)."""
    similarity = (stats["train_matrix"] @ vectorizer.transform([text]).T).toarray().ravel()
    best = np.argsort(-similarity)[:k]
    return [{"text": stats["train_texts"][i], "similarity": float(similarity[i]),
             "label": "arnaque" if stats["train_labels"][i] == 1 else "légitime"} for i in best]


def reliability_warnings(trace, text):
    """Reasons to be careful: the message looks unlike the SMS the models were trained on."""
    warnings = []
    kept = max(1, len(trace["kept"]))
    unknown_share = len(trace["unknown"]) / kept
    if unknown_share >= 0.3:
        warnings.append(f"{round(100 * unknown_share)} % des mots sont inconnus du réseau : il a peu appris sur ce vocabulaire.")
    if trace["truncated"]:
        warnings.append(f"Le message compte {len(trace['tokens'])} éléments : le réseau n'en lit que les {trace['max_len']} premiers "
                        "(les deux autres modèles lisent tout le texte).")
    letters = [ch for ch in text if ch.isalpha()]
    if letters and sum(1 for ch in letters if ord(ch) > 127) / len(letters) > 0.2:
        warnings.append("Le texte contient beaucoup de caractères non latins ou accentués : les modèles ont appris sur des SMS en anglais.")
    if len(text) > 320:
        warnings.append("Le message est bien plus long qu'un SMS (plus de 2 SMS enchaînés) : il ressemble plus à un e-mail, hors du domaine d'entraînement.")
    return warnings


# ------------------------------------------------------------------ written synthesis
def _fr(value, digits=1):
    return f"{value:.{digits}f}".replace(".", ",")


def _pct(value):
    return _fr(value, 0 if value >= 10 else 1) + " %"


def _times(ratio):
    return f"×{ratio:.0f}" if ratio >= 10 else f"×{_fr(ratio)}"


def _cap(text):
    return text[:1].upper() + text[1:]


def _plural(n, singular, plural):
    return singular if n <= 1 else plural


def write_summary(level, votes, rows, words, bal, neighbours, warnings):
    """Short written justification (French), built only from measured quantities. Returns a dict of paragraphs."""
    n_scam, n_models = sum(1 for _, v in votes if v), len(votes)
    if level == "high":
        decision = (f"Le message est classé « risque élevé » : les {n_models} modèles le jugent frauduleux. Ils reposent sur des "
                    "principes différents (un réseau récurrent, une régression logistique sur mots, un SVM sur groupes de caractères) : "
                    "leur accord est plus convaincant que le score d'un seul.")
    elif level == "low":
        decision = (f"Le message est classé « risque faible » : aucun des {n_models} modèles ne le juge frauduleux, "
                    "alors qu'ils reposent sur des principes différents.")
    else:
        decision = (f"Le message est classé « risque moyen » : {n_scam} {_plural(n_scam, 'modèle', 'modèles')} sur {n_models} "
                    f"{_plural(n_scam, 'le juge', 'le jugent')} frauduleux. Un désaccord apparaît quand un message ressemble à la fois à des "
                    f"arnaques et à des messages ordinaires ({'alerte : ' + ', '.join(n for n, v in votes if v)}). Mieux vaut alors vérifier par un autre canal.")

    def cue(row):
        if row["present"]:
            examples = ", ".join(f"« {m} »" for m in row["matched"][:3])
            return (f"{row['label'].lower()} ({examples}) : présent dans {_pct(row['pct_scam'])} des arnaques d'entraînement contre "
                    f"{_pct(row['pct_legit'])} des messages légitimes ({_times(row['ratio'])}, preuve {row['strength']})")
        return (f"{row['absent_label'].lower()} : {_pct(100 - row['pct_scam'])} des arnaques d'entraînement sont dans ce cas contre "
                f"{_pct(100 - row['pct_legit'])} des messages légitimes (preuve {row['strength']})")

    pro = [r for r in rows if r["direction"] == "scam"][:3]
    con = [r for r in rows if r["direction"] == "legit"][:3]
    content_words = [w for w in words if w["reliable"] and w["word"] not in FUNCTION_WORDS]
    reliable_scam_words = [w for w in content_words if w["z"] > 0][:3]
    reliable_legit_words = [w for w in content_words if w["z"] < 0][:3]

    if pro or reliable_scam_words:
        sentences = []
        if level == "low":
            sentences.append("Quelques éléments pourraient inquiéter, mais ils ne suffisent pas.")
        elif level == "medium":
            sentences.append("Voici ce qui va dans le sens d'une arnaque.")
        if pro:
            sentences.append("Indices structurels et tactiques : " + " ; ".join(cue(r) for r in sorted(pro, key=lambda r: -r["bits"])) + ".")
        if reliable_scam_words:
            sentences.append("Mots plus fréquents dans les arnaques (log-odds, z ≥ 1,96) : "
                             + ", ".join(f"« {w['word']} » ({_fr(w['per_1000_scam'])} pour 1 000 mots d'arnaque contre "
                                         f"{_fr(w['per_1000_legit'])} pour 1 000 mots légitimes, z = {_fr(w['z'])})"
                                         for w in reliable_scam_words) + ".")
        for_scam = " ".join(sentences)
    else:
        for_scam = "Aucun indice structurel, aucune tactique de persuasion et aucun mot ne pèse nettement en faveur d'une arnaque."

    if con or reliable_legit_words:
        sentences = []
        if con:
            sentences.append("Indices structurels : " + " ; ".join(cue(r) for r in sorted(con, key=lambda r: r["bits"])) + ".")
        if reliable_legit_words:
            sentences.append("Mots plus fréquents dans les messages légitimes : "
                             + ", ".join(f"« {w['word']} » ({_fr(w['per_1000_legit'])} pour 1 000 mots légitimes contre "
                                         f"{_fr(w['per_1000_scam'])} pour 1 000 mots d'arnaque, z = {_fr(w['z'])})"
                                         for w in reliable_legit_words) + ".")
        for_legit = " ".join(sentences)
    else:
        for_legit = "Aucun indice ne plaide nettement en faveur d'un message légitime."

    weak = [r for r in rows if r["direction"] == "neutral" and r["present"]]
    if weak:
        for_legit += " Indices présents mais trop faibles pour compter : " + ", ".join(r["label"].lower() for r in weak) + "."

    balance_text = (f"Les indices en faveur de l'arnaque totalisent {'+' if bal['scam_bits'] >= 0 else ''}{_fr(bal['scam_bits'], 1)} bits, "
                    f"ceux en faveur du message légitime {_fr(bal['legit_bits'], 1)} bits (un bit double la cote ; départ à {_fr(bal['prior_bits'], 1)} bits, "
                    f"qui reflète la part d'arnaques à l'entraînement). La somme sert à comparer les deux camps : les indices ne sont pas "
                    "indépendants (un message à lien contient souvent aussi des majuscules), elle ne se lit donc pas comme une probabilité.")

    reliability = list(warnings)
    if neighbours:
        best = neighbours[0]
        text = best["text"] if len(best["text"]) <= 90 else best["text"][:87] + "…"
        reliability.append(f"Le message d'entraînement le plus proche (similarité {_fr(best['similarity'], 2)}) est classé {best['label']} : « {text} ».")
        if best["similarity"] < 0.3:
            reliability.append("Aucun message d'entraînement ne lui ressemble vraiment : les modèles extrapolent, la prudence s'impose.")
    return {"decision": decision, "for_scam": for_scam, "for_legit": for_legit, "balance": balance_text, "reliability": reliability}


def build_dossier(text, level, votes, stats, vectorizer, logreg, threshold_lr, trace):
    """All the evidence for one message, ready for the interface."""
    rows = signal_evidence(text, stats)
    rows_sorted = sorted(rows, key=lambda row: abs(row["bits"]), reverse=True)
    words = discriminating_words(text, stats)
    bal = balance(rows, stats)
    neighbours = nearest_messages(text, vectorizer, stats)
    warnings = reliability_warnings(trace, text)
    return {"rows": rows_sorted, "words": words, "balance": bal, "breakdown": score_breakdown(text, vectorizer, logreg, threshold_lr),
            "neighbours": neighbours, "warnings": warnings,
            "summary": write_summary(level, votes, rows_sorted, words, bal, neighbours, warnings)}


def evidence_as_reasons(dossier, level, limit=5):
    """Strongest cues as (level, title, detail) tuples for the short 'Pourquoi ?' list of the home page."""
    items = []
    for row in dossier["rows"]:
        if row["direction"] == "neutral":
            continue
        if row["present"]:
            title = f"{row['label']} : preuve {row['strength']}"
            detail = (f"Présent dans {_pct(row['pct_scam'])} des arnaques d'entraînement contre {_pct(row['pct_legit'])} des messages "
                      f"légitimes ({_times(row['ratio'])} ; {'+' if row['bits'] > 0 else ''}{_fr(row['bits'], 1)} bits). {row['why']}")
        else:
            title = f"{row['absent_label']} : preuve {row['strength']}"
            detail = (f"{_pct(100 - row['pct_scam'])} des arnaques d'entraînement sont dans ce cas contre {_pct(100 - row['pct_legit'])} "
                      f"des messages légitimes ({_fr(row['bits'], 1)} bits).")
        items.append(("scam" if row["bits"] > 0 else "legit", title, detail))
    for word in dossier["words"]:
        if word["reliable"] and word["word"] not in FUNCTION_WORDS:
            side = "scam" if word["z"] > 0 else "legit"
            title = f"Mot {'suspect' if side == 'scam' else 'de conversation courante'} : « {word['word']} » (z = {_fr(word['z'])})"
            detail = (f"Fréquence : {_fr(word['per_1000_scam'])} pour 1 000 mots d'arnaque contre {_fr(word['per_1000_legit'])} pour 1 000 mots de "
                      f"messages légitimes ({word['docs_scam']} messages d'arnaque et {word['docs_legit']} messages légitimes le contiennent).")
            items.append((side, title, detail))
    first = "legit" if level == "low" else "scam"      # show the side that matches the verdict first
    items.sort(key=lambda item: 0 if item[0] == first else 1)
    return items[:limit]
