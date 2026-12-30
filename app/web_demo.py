"""Web demo (Streamlit): analyse an SMS, see the verdict, the reasons and every processing step.

Run from the project root:   streamlit run app/web_demo.py
Needs: pip install -r requirements-demo.txt   and   models/final_model.pt (saved by the notebook).
"""
import html
import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))          # so that `import src...` works from any folder

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.models.baseline import predict_proba  # noqa: E402
from src.models.evidence import build_dossier, evidence_as_reasons, evidence_statistics  # noqa: E402
from src.models.explain import (ADVICE, class_statistics, load_baseline, load_char_svm,  # noqa: E402
                                pipeline_trace, risk_level, word_table)
from src.models.predict import load_model, predict, scam_logit  # noqa: E402

MODEL_PATH = ROOT / "models" / "final_model.pt"
CLEAN_CSV = ROOT / "data" / "processed" / "mendeley_clean.csv"
SPLITS_CSV = ROOT / "data" / "processed" / "splits.csv"
REPORTS = ROOT / "reports"
MAX_CHARS = 1000

EXAMPLES = {
    "Gain": "URGENT! You have won a £1000 prize. Call 09061701461 to claim now",
    "Colis": "Your parcel is held. Pay the fee here: http://dhl-track-pay.co/x",
    "Banque": "Your bank account is suspended. Verify your details now: http://secure-bank-login.co",
    "Ami": "Hey, are we still on for dinner at 8 tonight?",
    "Cours": "Can you send me the notes from class? thanks",
    "Retard": "Running 10 min late, start without me",
}
PAGES = [("home", "🏠  Accueil"), ("analysis", "🔬  Analyse détaillée"), ("history", "🕘  Historique"),
         ("performance", "📊  Performances"), ("settings", "⚙️  Paramètres")]
RISK_STYLE = {"high": ("#fdecea", "#c0392b", "⚠️"), "medium": ("#fff4e0", "#d9822b", "⚠️"), "low": ("#e8f7ee", "#1e8449", "✅")}

st.set_page_config(page_title="ScamDetect", page_icon="🛡️", layout="wide")

st.markdown("""
<style>
  .block-container {padding-top: 1.6rem; max-width: 1250px;}
  h1, h2, h3 {color: #14213d;}
  section[data-testid="stSidebar"] {background: linear-gradient(180deg, #0b2a6f, #0a1f52);}
  section[data-testid="stSidebar"] * {color: #e8eefc;}
  section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {
      background: transparent; border: 0; justify-content: flex-start; color: #cfdcff;}
  section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover {background: rgba(255,255,255,.08);}
  section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
      background: #1457d9; border: 0; justify-content: flex-start; color: white;}
  section[data-testid="stSidebar"] button div {justify-content: flex-start !important; width: 100%;}
  section[data-testid="stSidebar"] button p {text-align: left; width: 100%;}
  .brand {font-size: 1.5rem; font-weight: 700; margin: 4px 0 18px 0; color: white;}
  div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div > div > .input-card-marker),
  div[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 16px; background: white; border: 0;
      box-shadow: 0 1px 6px rgba(20, 33, 61, .08);}
  .card {background: white; border-radius: 16px; padding: 18px 22px; margin-bottom: 16px;
         box-shadow: 0 1px 6px rgba(20, 33, 61, .08); color: #14213d;}
  .card h4 {margin: 0 0 10px 0; font-size: 1.05rem;}
  .risk {border-radius: 14px; padding: 16px 20px; display: flex; justify-content: space-between; align-items: center;}
  .risk h3 {margin: 0; font-size: 1.5rem;}
  .risk p {margin: 2px 0 0 0;}
  .circle {border: 2px solid; border-radius: 50px; padding: 8px 18px; text-align: center; background: rgba(255,255,255,.6);}
  .circle b {font-size: 1.6rem; display: block; line-height: 1.1;}
  .circle span {font-size: .75rem;}
  .reason {display: flex; gap: 10px; margin: 9px 0; align-items: flex-start;}
  .dot {min-width: 11px; height: 11px; border-radius: 50%; margin-top: 7px;}
  .dot.scam {background: #e8590c;} .dot.legit {background: #2f9e44;} .dot.info {background: #868e96;}
  .reason b {display: block;} .reason span {font-size: .92rem; color: #3b4a63;}
  .stat {display: flex; gap: 12px; align-items: center; padding: 8px 0; border-bottom: 1px solid #eef1f6;}
  .stat:last-child {border-bottom: 0;}
  .stat b {font-size: 1.25rem; display: block; line-height: 1.2;} .stat span {font-size: .82rem; color: #5b6b86;}
  .recent {display: flex; justify-content: space-between; gap: 8px; padding: 8px 0; border-bottom: 1px solid #eef1f6; font-size: .9rem;}
  .recent:last-child {border-bottom: 0;}
  .badge {border-radius: 12px; padding: 2px 10px; font-size: .78rem; font-weight: 600; white-space: nowrap; height: fit-content;}
  .badge.high {background: #fdecea; color: #c0392b;} .badge.medium {background: #fff4e0; color: #b8661a;}
  .badge.low {background: #e3f5e9; color: #1e8449;}
  .step {display: flex; gap: 14px; margin-bottom: 14px;}
  .num {min-width: 34px; height: 34px; border-radius: 50%; background: #1457d9; color: white; display: flex;
        align-items: center; justify-content: center; font-weight: 700;}
  .step-body {flex: 1; background: white; border-radius: 14px; padding: 12px 18px; box-shadow: 0 1px 6px rgba(20,33,61,.08);}
  .step-body h5 {margin: 0 0 6px 0; font-size: 1rem; color: #14213d;}
  .step-body p {margin: 4px 0; font-size: .92rem; color: #3b4a63;}
  code {background: #eef2fb; border-radius: 5px; padding: 1px 6px; color: #14213d;}
  .chip {display: inline-block; padding: 3px 9px; margin: 3px 3px 3px 0; border-radius: 8px; background: #eef2fb; color: #14213d;}
  .chip.unk {background: #ffe8cc; color: #7a3e00;} .chip.pos {background: rgba(232,89,12,.28);} .chip.neg {background: rgba(47,158,68,.28);}
  .cell {display: inline-block; width: 13px; height: 13px; margin: 1px; border-radius: 3px; background: #1457d9;}
  .cell.pad {background: #d5dbe8;}
  .meter {position: relative; height: 14px; border-radius: 8px; margin: 18px 0 4px 0;
          background: linear-gradient(90deg, #2f9e44, #f1c40f 55%, #e8590c);}
  .meter .needle {position: absolute; top: -6px; width: 4px; height: 26px; background: #111; border-radius: 2px;}
  .meter .limit {position: absolute; top: -9px; height: 32px; border-left: 2px dashed #444;}
  .legend {display: flex; justify-content: space-between; font-size: .78rem; color: #5b6b86;}
</style>
""", unsafe_allow_html=True)


def fr(value, digits=1):
    # 12.3 -> "12,3"
    return f"{value:.{digits}f}".replace(".", ",")


def esc(text):
    return html.escape(str(text))


# ------------------------------------------------------------------ loading (cached)
@st.cache_resource
def get_network():
    return load_model(MODEL_PATH)


@st.cache_resource(show_spinner="Préparation des modèles de comparaison (quelques secondes)...")
def get_others():
    # Rebuilds the processed data if needed, then trains the two classical models from it.
    if not (CLEAN_CSV.exists() and SPLITS_CSV.exists()):
        for module in ("src.data.clean", "src.data.split"):
            subprocess.run([sys.executable, "-m", module], cwd=ROOT, check=True, capture_output=True)
    vectorizer, logreg, threshold_lr = load_baseline(CLEAN_CSV, SPLITS_CSV)
    svm_vectorizer, svm, threshold_svm = load_char_svm(CLEAN_CSV, SPLITS_CSV)
    stats = class_statistics(CLEAN_CSV, SPLITS_CSV)
    evidence = evidence_statistics(CLEAN_CSV, SPLITS_CSV, vectorizer)
    return {"lr": (vectorizer, logreg, threshold_lr), "svm": (svm_vectorizer, svm, threshold_svm), "stats": stats,
            "evidence": evidence}


def read_report(name):
    path = REPORTS / name
    return pd.read_csv(path) if path.exists() else None


# ------------------------------------------------------------------ analysis of one message
def analyse(text):
    model, vocab, threshold, max_len = get_network()
    others = get_others()
    vectorizer, logreg, threshold_lr = others["lr"]
    svm_vectorizer, svm, threshold_svm = others["svm"]

    label, probability = predict(text, model, vocab, threshold, max_len)
    margin = scam_logit(text, model, vocab, max_len) - math.log(threshold / (1 - threshold))
    p_lr = float(predict_proba(vectorizer, logreg, [text])[0])
    svm_margin = float(svm.decision_function(svm_vectorizer.transform([text]))[0]) - threshold_svm
    kind = "BiLSTM" if model.bidirectional else "LSTM"
    votes = [(kind, label == "SCAM"), ("TF-IDF + LR", p_lr >= threshold_lr), ("SVM caractères", svm_margin >= 0)]
    level, level_title, level_text = risk_level(votes)
    words = word_table(text, vectorizer, logreg, others["stats"])
    trace = pipeline_trace(text, model, vocab, max_len)
    dossier = build_dossier(text, level, votes, others["evidence"], vectorizer, logreg, threshold_lr, trace)
    return {"text": text, "time": datetime.now(), "kind": kind, "label": label, "margin": margin,
            "probability": probability, "p_lr": p_lr, "threshold_lr": threshold_lr, "svm_margin": svm_margin,
            "votes": votes, "level": level, "level_title": level_title, "level_text": level_text, "words": words,
            "dossier": dossier, "reasons": evidence_as_reasons(dossier, level),
            "trace": trace, "threshold": threshold}


def run_analysis(text):
    text = text.strip()
    if not text:
        return
    result = analyse(text)
    st.session_state["analysis"] = result
    history = st.session_state.setdefault("history", [])
    history.append({"time": result["time"], "text": text, "level": result["level"], "title": result["level_title"],
                    "votes": sum(1 for _, v in result["votes"] if v), "n_votes": len(result["votes"]),
                    "score": result["margin"]})


def use_example(text):
    st.session_state["sms"] = text
    run_analysis(text)


def go(page):
    st.session_state["page"] = page


# ------------------------------------------------------------------ sidebar
if not MODEL_PATH.exists():
    st.error("Fichier du modèle introuvable : `models/final_model.pt`. "
             "Exécutez `notebooks/00_full_project.ipynb` jusqu'à la fin : ses dernières cellules enregistrent le modèle.")
    st.stop()

page = st.session_state.setdefault("page", "home")
with st.sidebar:
    st.markdown('<div class="brand">🛡️ ScamDetect</div>', unsafe_allow_html=True)
    for key, label in PAGES:
        st.button(label, key=f"nav_{key}", width="stretch", on_click=go, args=(key,),
                  type="primary" if page == key else "secondary")
    st.markdown("---")
    network_info = get_network()
    st.caption(f"Modèle principal : {'BiLSTM' if network_info[0].bidirectional else 'LSTM'}  \n"
               "Projet NLP : détection d'arnaques par SMS  \nDonnées : Mendeley (Mishra & Soni)")

history = st.session_state.get("history", [])
analysis = st.session_state.get("analysis")


def reasons_block(reasons, limit=None):
    shown = reasons if limit is None else reasons[:limit]
    return "".join(f'<div class="reason"><div class="dot {lvl}"></div><div><b>{esc(title)}</b><span>{esc(detail)}</span></div></div>'
                   for lvl, title, detail in shown)


def recent_rows(items):
    if not items:
        return '<span style="color:#5b6b86">Aucune analyse pour le moment.</span>'
    return "".join(
        f'<div class="recent"><div>{esc(h["text"][:42])}{"…" if len(h["text"]) > 42 else ""}<br>'
        f'<small style="color:#5b6b86">{h["time"]:%d/%m/%Y %H:%M}</small></div>'
        f'<span class="badge {h["level"]}">{esc(h["title"])}</span></div>' for h in reversed(items[-5:]))


# ================================================================== PAGE : ACCUEIL
if page == "home":
    st.title("Détection de scams")
    st.caption("Analysez un SMS pour savoir s'il ressemble à une arnaque, et comprendre pourquoi.")
    left, right = st.columns([2.1, 1])

    with left:
        with st.container(border=True):
            st.markdown('<h4 style="margin:0 0 8px 0">💬 Message à analyser</h4>', unsafe_allow_html=True)
            columns = st.columns(len(EXAMPLES))
            for column, (name, text) in zip(columns, EXAMPLES.items()):
                column.button(name, key=f"ex_{name}", width="stretch", on_click=use_example, args=(text,))
            message = st.text_area("SMS", key="sms", height=120, max_chars=MAX_CHARS, label_visibility="collapsed",
                                   placeholder="Collez ou tapez un SMS ici (en anglais)...")
            st.caption(f"{len(message)} / {MAX_CHARS} caractères · le modèle a été entraîné sur des SMS en anglais ; "
                       "les e-mails et les URL seules ne sont pas pris en charge.")
            if st.button("🔍 Analyser", type="primary", width="stretch"):
                run_analysis(message)
                analysis = st.session_state.get("analysis")

        if analysis:
            background, colour, icon = RISK_STYLE[analysis["level"]]
            n_scam = sum(1 for _, v in analysis["votes"] if v)
            st.markdown(
                f'<div class="card"><h4>Résultat de l\'analyse <small style="float:right;font-weight:400;color:#5b6b86">'
                f'Analysé le {analysis["time"]:%d/%m/%Y à %H:%M}</small></h4>'
                f'<div class="risk" style="background:{background};color:{colour}">'
                f'<div><h3>{icon} {esc(analysis["level_title"])}</h3><p style="color:#3b4a63">{esc(analysis["level_text"])}</p></div>'
                f'<div class="circle" style="border-color:{colour}"><b>{n_scam}/{len(analysis["votes"])}</b>'
                f'<span>modèles alertent</span></div></div>'
                f'<h4 style="margin-top:16px">Pourquoi ?</h4><p style="color:#3b4a63">{esc(analysis["dossier"]["summary"]["decision"])}</p>'
                f'{reasons_block(analysis["reasons"])}'
                + "".join(f'<div class="reason"><div class="dot info"></div><div><b>À savoir</b><span>{esc(w)}</span></div></div>'
                          for w in analysis["dossier"]["summary"]["reliability"]) +
                f'<p style="color:#5b6b86;font-size:.82rem;margin-top:6px">Chaque fréquence est mesurée sur les messages d\'entraînement '
                f'(bits = poids de preuve, un bit double la cote). Méthodes et références : « Analyse détaillée », section 4.</p>'
                f'<h4 style="margin-top:16px">Que faire ?</h4>'
                + "".join(f'<div class="reason"><div class="dot info"></div><div><span>{esc(a)}</span></div></div>'
                          for a in ADVICE[analysis["level"]]) + "</div>", unsafe_allow_html=True)
            st.button("Voir l'analyse détaillée, étape par étape  →", on_click=go, args=("analysis",))
        else:
            st.info("Choisissez un exemple ou tapez un message, puis cliquez sur « Analyser ».")

    with right:
        n_alerts = sum(1 for h in history if h["level"] != "low")
        perf = read_report("results_binary_confusion.csv")
        f1_text = "—"
        if perf is not None:
            row = perf[perf["model"].str.contains("LSTM")]
            if len(row):
                f1_text = fr(float(row.iloc[0]["F1_scam"]), 3)
        st.markdown(
            f'<div class="card"><h4>Statistiques <small style="font-weight:400;color:#5b6b86">(cette session)</small></h4>'
            f'<div class="stat"><div>🔍</div><div><b>{len(history)}</b><span>Analyses effectuées</span></div></div>'
            f'<div class="stat"><div>⚠️</div><div><b>{n_alerts}</b><span>Messages signalés (risque moyen ou élevé)</span></div></div>'
            f'<div class="stat"><div>🎯</div><div><b>{f1_text}</b><span>F1 du réseau sur le jeu de test (voir Performances)</span></div></div></div>'
            f'<div class="card"><h4>Analyses récentes</h4>{recent_rows(history)}</div>', unsafe_allow_html=True)

# ================================================================== PAGE : ANALYSE DÉTAILLÉE
elif page == "analysis":
    st.title("Analyse détaillée")
    if not analysis:
        st.info("Aucune analyse pour le moment. Allez sur l'accueil, choisissez un exemple ou analysez un message.")
        st.button("← Retour à l'accueil", on_click=go, args=("home",))
        st.stop()

    t, a = analysis["trace"], analysis
    background, colour, icon = RISK_STYLE[a["level"]]
    st.markdown(f'<div class="risk" style="background:{background};color:{colour}"><div><h3>{icon} {esc(a["level_title"])}</h3>'
                f'<p style="color:#3b4a63">{esc(a["text"])}</p></div></div>', unsafe_allow_html=True)

    st.subheader("1. Du texte brut à la décision : toutes les étapes")
    unknown_set = set(t["unknown"])
    token_chips = "".join(f'<span class="chip{" unk" if w in unknown_set else ""}">{esc(w)}</span>' for w in t["kept"])
    index_chips = "".join(f'<span class="chip{" unk" if i == 1 else ""}">{esc(w)} → <code>{i}</code></span>'
                          for w, i in zip(t["kept"], t["ids"]))
    cells = "".join('<span class="cell"></span>' for _ in range(t["length"])) + "".join(
        '<span class="cell pad"></span>' for _ in range(t["padding"]))
    gauge_position = min(1.0, max(0.0, 0.5 + a["margin"] / 16))
    vocab_fmt = f'{t["vocab_size"]:,}'.replace(",", " ")
    changed = "oui" if t["cleaned"] != t["original"] else "non, le texte était déjà propre"
    vector = " ; ".join(str(v).replace(".", ",") for v in t["first_word_vector"])
    first_word = esc(t["kept"][0]) if t["kept"] else "—"
    directions = "dans les deux sens (avant et arrière)" if t["bidirectional"] else "dans un seul sens (de gauche à droite)"
    steps = [
        ("Message reçu", f'<p><code>{esc(t["original"])}</code></p>'),
        ("Nettoyage", f'<p>Espaces en trop supprimés (modifié : {changed}), puis passage en minuscules.</p>'
                      f'<p>Avant : <code>{esc(t["original"])}</code><br>Après : <code>{esc(t["lowered"])}</code></p>'),
        ("Découpage en mots (tokenisation)", f'<p>Le texte est coupé en {len(t["tokens"])} éléments : mots, nombres et symboles.</p>'
                                             f'<p>{token_chips}</p>'
                                             + ('<p>⚠️ Message tronqué : seuls les premiers éléments sont gardés.</p>' if t["truncated"] else "")),
        ("Vocabulaire : chaque mot devient un numéro",
         f'<p>Le réseau ne lit pas des mots mais des numéros (vocabulaire de {vocab_fmt} mots appris sur les messages d\'entraînement). '
         f'{t["known_count"]} éléments connus sur {len(t["kept"])}.</p><p>{index_chips}</p>'
         + (f'<p>En orange : mots inconnus, remplacés par le numéro <code>1</code> (<code>&lt;unk&gt;</code>) : '
            f'{", ".join(esc(w) for w in t["unknown"])}.</p>' if t["unknown"] else "")),
        ("Longueur fixe (padding)", f'<p>Tous les messages ont la même longueur : {t["max_len"]} cases. '
                                    f'Ici {t["length"]} cases utiles (bleu) et {t["padding"]} cases de remplissage (gris), que le réseau ignore.</p>'
                                    f'<p>{cells}</p>'),
        ("Embedding : chaque numéro devient un vecteur",
         f'<p>Chaque numéro est remplacé par une liste de {t["emb_dim"]} nombres apprise pendant l\'entraînement.</p>'
         f'<p>Exemple pour « {first_word} » : <code>[{vector}, …]</code></p>'),
        (f'{a["kind"]} : lecture de la séquence',
         f'<p>Le réseau lit les vecteurs {directions} et résume le message en {t["hidden"]} nombres '
         f'({t["hidden"] * (2 if t["bidirectional"] else 1)} pour la couche finale).</p>'),
        ("Score et seuil de décision",
         f'<p>La couche finale donne un score brut : <b>{fr(t["logit"], 2)}</b>. Le seuil de décision (choisi sur la validation) '
         f'correspond à {fr(a["threshold"] * 100, 1)} % de probabilité. Score relatif au seuil : <b>{a["margin"]:+.1f}</b> '
         f'({"au-dessus : arnaque" if a["margin"] >= 0 else "en dessous : légitime"}).</p>'
         f'<div class="meter"><div class="limit" style="left:50%"></div><div class="needle" style="left:calc({gauge_position * 100:.1f}% - 2px)"></div></div>'
         f'<div class="legend"><span>légitime</span><span>pointillés = seuil</span><span>arnaque</span></div>'),
        ("Autres modèles et décision finale",
         f'<p>Deux modèles plus simples relisent le message : TF-IDF + régression logistique (probabilité {fr(a["p_lr"] * 100, 0)} %, '
         f'seuil {fr(a["threshold_lr"] * 100, 0)} %) et SVM sur groupes de caractères (score relatif au seuil {a["svm_margin"]:+.2f}).</p>'
         f'<p>Vote : ' + " · ".join(f'<b>{esc(n)}</b> : {"arnaque" if v else "légitime"}' for n, v in a["votes"]) +
         f' → <b>{esc(a["level_title"])}</b>.</p>'),
    ]
    st.markdown("".join(f'<div class="step"><div class="num">{i}</div><div class="step-body"><h5>{esc(title)}</h5>{body}</div></div>'
                        for i, (title, body) in enumerate(steps, start=1)), unsafe_allow_html=True)

    st.subheader("2. Analyse mot à mot")
    st.caption("Poids = contribution du mot dans le modèle TF-IDF + régression logistique (positif : pousse vers « arnaque »). "
               "Les pourcentages viennent des messages d'entraînement.")
    words = a["words"]
    if words:
        scale = max(abs(w["weight"]) for w in words) or 1.0
        chips = "".join(
            f'<span class="chip {"pos" if w["weight"] > 0.25 * scale else "neg" if w["weight"] < -0.25 * scale else ""}" '
            f'title="{w["weight"]:+.2f}">{esc(w["word"])}</span>' for w in sorted(words, key=lambda w: t["tokens"].index(w["word"])))
        st.markdown(f'<div class="card">{chips}<br><small style="color:#5b6b86">Orange : indice d\'arnaque · vert : indice de message légitime · gris : neutre ou mot inconnu</small></div>',
                    unsafe_allow_html=True)
        table = pd.DataFrame([{"Mot": w["word"], "Poids": round(w["weight"], 2),
                               "Dans les arnaques (%)": w["in_scams_pct"], "Dans les légitimes (%)": w["in_legit_pct"],
                               "Lecture": "🔴 indice d'arnaque" if w["weight"] > 0.25 * scale else
                                          "🟢 indice légitime" if w["weight"] < -0.25 * scale else "⚪ neutre"} for w in words])
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            "Dans les arnaques (%)": st.column_config.ProgressColumn(format="%.1f %%", min_value=0, max_value=100),
            "Dans les légitimes (%)": st.column_config.ProgressColumn(format="%.1f %%", min_value=0, max_value=100)})

    st.subheader("3. Scores des trois modèles")
    scores = pd.DataFrame([
        {"Modèle": f'{a["kind"]} (réseau)', "Score": f'{a["margin"]:+.1f} (relatif au seuil)', "Décision": "arnaque" if a["votes"][0][1] else "légitime"},
        {"Modèle": "TF-IDF + régression logistique", "Score": f'{fr(a["p_lr"] * 100, 0)} % de probabilité', "Décision": "arnaque" if a["votes"][1][1] else "légitime"},
        {"Modèle": "SVM sur caractères", "Score": f'{a["svm_margin"]:+.2f} (relatif au seuil)', "Décision": "arnaque" if a["votes"][2][1] else "légitime"}])
    st.dataframe(scores, hide_index=True, width="stretch")

    d = a["dossier"]
    summary = d["summary"]
    st.subheader("4. Dossier de justification")
    st.caption("Chaque affirmation s'appuie sur une quantité mesurée sur les messages d'entraînement (jamais sur le jeu de test) et sur une "
               "méthode publiée ; les références sont en bas de page.")
    st.markdown(
        f'<div class="card"><h4>4.1 Synthèse rédigée</h4>'
        f'<p><b>Décision.</b> {esc(summary["decision"])}</p>'
        f'<p><b>Ce qui va dans le sens d\'une arnaque.</b> {esc(summary["for_scam"])}</p>'
        f'<p><b>Ce qui va dans le sens d\'un message légitime.</b> {esc(summary["for_legit"])}</p>'
        f'<p><b>Bilan.</b> {esc(summary["balance"])}</p>'
        f'<p><b>Fiabilité de l\'analyse.</b> {esc(" ".join(summary["reliability"]) or "Aucune alerte.")}</p></div>', unsafe_allow_html=True)

    st.markdown("#### 4.2 Indices structurels et tactiques de persuasion")
    st.caption("✔ = indice présent dans le message, ✘ = indice absent. Rapport de vraisemblance = fréquence de l'indice chez les arnaques ÷ fréquence chez les messages légitimes (poids de preuve en bits = "
               "log₂ du rapport). Pour un indice absent, c'est l'absence qui est comparée. Échelle de Jeffreys / Kass & Raftery : "
               "faible < ×3 · modérée < ×20 · forte < ×150 · très forte au-delà.")
    evidence_table = pd.DataFrame([{
        "Indice": ("✔ " if row["present"] else "✘ ") + (row["label"] if row["present"] else row["absent_label"]) + f' ({row["family"].lower()})',
        "Dans les arnaques (%)": row["pct_scam"] if row["present"] else 100 - row["pct_scam"],
        "Dans les légitimes (%)": row["pct_legit"] if row["present"] else 100 - row["pct_legit"],
        "Rapport": f"×{row['ratio']:.1f}".replace(".", ",") if row["ratio"] >= 1 else f"÷{1 / row['ratio']:.1f}".replace(".", ","),
        "Poids (bits)": round(row["bits"], 1), "Force": row["strength"],
        "Sens": "🔴 arnaque" if row["direction"] == "scam" else "🟢 légitime" if row["direction"] == "legit" else "⚪ neutre"}
        for row in d["rows"]])
    st.dataframe(evidence_table, hide_index=True, width="stretch", column_config={
        "Dans les arnaques (%)": st.column_config.ProgressColumn(format="%.1f %%", min_value=0, max_value=100),
        "Dans les légitimes (%)": st.column_config.ProgressColumn(format="%.1f %%", min_value=0, max_value=100)})
    matched = [f'**{r["label"]}** : ' + ", ".join(f"« {m} »" for m in r["matched"][:6]) for r in d["rows"] if r["present"] and r["matched"]]
    if matched:
        st.markdown("Éléments repérés dans le message :  \n" + "  \n".join(matched))
    bal = d["balance"]
    columns = st.columns(3)
    columns[0].metric("Indices vers l'arnaque", f'+{fr(bal["scam_bits"], 1)} bits')
    columns[1].metric("Indices vers le légitime", f'{fr(bal["legit_bits"], 1)} bits')
    columns[2].metric("Point de départ (part d'arnaques)", f'{fr(bal["prior_bits"], 1)} bits')

    st.markdown("#### 4.3 Mots discriminants (log-odds, a priori de Dirichlet informatif)")
    st.caption("z = écart standardisé entre la fréquence du mot chez les arnaques et chez les messages légitimes (méthode « Fightin' Words »). "
               "Un mot est jugé fiable si |z| ≥ 1,96 et s'il est au moins deux fois plus fréquent d'un côté. Fréquences pour 1 000 mots.")
    word_rows = pd.DataFrame([{"Mot": w["word"], "z": round(w["z"], 1), "Pour 1 000 mots d'arnaque": round(w["per_1000_scam"], 1),
                               "Pour 1 000 mots légitimes": round(w["per_1000_legit"], 1),
                               "Messages d'arnaque": w["docs_scam"], "Messages légitimes": w["docs_legit"],
                               "Lecture": ("inconnu à l'entraînement" if not w["known"] else
                                           ("🔴 fiable, côté arnaque" if w["z"] > 0 else "🟢 fiable, côté légitime") if w["reliable"] else
                                           "⚪ écart trop faible ou incertain")} for w in d["words"]])
    st.dataframe(word_rows, hide_index=True, width="stretch")

    st.markdown("#### 4.4 Décomposition exacte du score de la régression logistique")
    breakdown = d["breakdown"]
    st.caption("Pour un modèle linéaire, l'explication est le modèle lui-même : score = biais + somme (poids × valeur TF-IDF) ; "
               "la somme ci-dessous est exacte, aucune approximation (LIME approche cette décomposition pour les autres modèles).")
    columns = st.columns(4)
    columns[0].metric("Biais du modèle", f'{breakdown["intercept"]:+.2f}'.replace(".", ","))
    columns[1].metric("Mots vers l'arnaque", f'{breakdown["positive"]:+.2f}'.replace(".", ","))
    columns[2].metric("Mots vers le légitime", f'{breakdown["negative"]:+.2f}'.replace(".", ","))
    columns[3].metric("Score total / seuil", f'{breakdown["score"]:+.2f} / {breakdown["threshold_score"]:+.2f}'.replace(".", ","))
    gap = f'{breakdown["margin"]:+.2f}'.replace(".", ",")
    st.markdown(f'Le score est **{"au-dessus" if breakdown["margin"] >= 0 else "en dessous"}** du seuil de décision (écart {gap}) : '
                f'la régression logistique classe donc le message « {"arnaque" if breakdown["margin"] >= 0 else "légitime"} ».')
    if breakdown["parts"]:
        st.dataframe(pd.DataFrame([{"Terme (mot ou paire de mots)": name, "Contribution": round(value, 3),
                                    "Sens": "🔴 arnaque" if value > 0 else "🟢 légitime"} for name, value in breakdown["parts"][:12]]),
                     hide_index=True, width="stretch")

    st.markdown("#### 4.5 Messages d'entraînement les plus proches")
    st.caption("Explication par l'exemple : similarité de cosinus sur les vecteurs TF-IDF (1 = même texte, 0 = aucun mot commun).")
    st.dataframe(pd.DataFrame([{"Similarité": round(n["similarity"], 2), "Classe": n["label"], "Message d'entraînement": n["text"]}
                               for n in d["neighbours"]]), hide_index=True, width="stretch")

    with st.expander("4.6 Méthodes et références"):
        st.markdown("""
**Pourquoi ces méthodes ?** Les travaux sur le filtrage du spam SMS et des SMS de phishing décrivent les messages par des indices de contenu
(lien, numéro de téléphone, adresse e-mail, mots-clés) et comparent des classifieurs ; l'explication d'une décision individuelle se fait par
l'importance des termes et par des exemples proches. Nous reprenons ces idées avec des quantités mesurées sur notre jeu d'entraînement.

| Élément de l'interface | Méthode | Référence |
|---|---|---|
| Indices lien / téléphone / e-mail, mots-clés, comparaison de classifieurs | Analyse de contenu des SMS | Almeida et al. (2011) ; Mishra & Soni (2023) |
| Poids de preuve en bits, rapport de vraisemblance | Rapport de vraisemblance, filtres bayésiens naïfs | Good (1950) ; Sahami et al. (1998) |
| Échelle faible / modérée / forte / très forte | Échelle de Jeffreys pour les facteurs de Bayes | Jeffreys (1961) ; Kass & Raftery (1995) |
| Mots discriminants et z | Log-odds pondéré, a priori de Dirichlet informatif (α₀ = 500) | Monroe, Colaresi & Quinn (2008) |
| Décomposition du score TF-IDF + LR | Modèle linéaire interprétable par construction ; LIME en est l'approximation locale pour les autres modèles | Ribeiro, Singh & Guestrin (2016) |
| Urgence, gain, autorité, menace, action | Principes de persuasion appliqués au phishing | Cialdini (2009) ; Akbar (2014) ; Ferreira, Coventry & Lenzini (2015) |

**Limites.** Les listes de mots de la persuasion sont écrites par l'équipe (leur fréquence réelle est mesurée, pas supposée). Les indices sont
corrélés : leur somme sert à comparer deux camps, pas à fabriquer une probabilité. Les fréquences viennent d'un seul jeu de données de SMS en
anglais. Le réseau récurrent n'est pas expliqué directement : l'explication décrit les données et un modèle linéaire qui en lit les mêmes indices.
""")

# ================================================================== PAGE : HISTORIQUE
elif page == "history":
    st.title("Historique")
    if not history:
        st.info("Aucune analyse dans cette session.")
    else:
        frame = pd.DataFrame([{"Heure": h["time"].strftime("%d/%m/%Y %H:%M"), "Message": h["text"], "Risque": h["title"],
                               "Modèles qui alertent": f'{h["votes"]}/{h["n_votes"]}', "Score réseau": round(h["score"], 1)}
                              for h in reversed(history)])
        st.dataframe(frame, hide_index=True, width="stretch")
        left, right = st.columns(2)
        left.download_button("Télécharger en CSV", frame.to_csv(index=False).encode("utf-8"), "historique.csv", "text/csv")
        if right.button("Effacer l'historique"):
            st.session_state["history"] = []
            st.rerun()
    st.caption("L'historique est gardé en mémoire pendant la session seulement : rien n'est enregistré sur le disque.")

# ================================================================== PAGE : PERFORMANCES
elif page == "performance":
    st.title("Performances des modèles")
    st.caption("Jeu de test : 875 messages dont 150 arnaques, mis de côté au départ et jamais utilisés pour choisir un modèle ou un seuil. "
               "Source : tableaux `reports/results_*.csv` (script `python -m src.analysis.extra_analyses`).")
    confusion = read_report("results_binary_confusion.csv")
    char_svm = read_report("results_char_svm.csv")
    if confusion is None:
        st.info("Lancez `python -m src.analysis.extra_analyses` pour créer les tableaux de résultats.")
    else:
        table = pd.concat([confusion, char_svm]) if char_svm is not None else confusion
        columns = st.columns(len(table))
        for column, (_, row) in zip(columns, table.iterrows()):
            column.metric(row["model"].replace(" (final_model.pt)", ""), f"F1 {fr(row['F1_scam'], 3)}")
            fn, fp = int(row["FN"]), int(row["FP"])
            column.caption(f"{fn} arnaque{'s' if fn > 1 else ''} manquée{'s' if fn > 1 else ''} · "
                           f"{fp} fausse{'s' if fp > 1 else ''} alerte{'s' if fp > 1 else ''}")
        shown = table[["model", "TP", "FP", "FN", "TN", "precision_scam", "recall_scam", "F1_scam", "macro_F1", "PR_AUC"]].rename(
            columns={"model": "Modèle", "precision_scam": "Précision", "recall_scam": "Rappel", "F1_scam": "F1 arnaque",
                     "macro_F1": "F1 macro", "PR_AUC": "PR-AUC"})
        st.dataframe(shown, hide_index=True, width="stretch")
        st.caption("TP = arnaques détectées · FN = arnaques manquées · FP = messages légitimes signalés à tort · "
                   "TN = messages légitimes laissés tranquilles. La ligne du réseau est un seul modèle sauvegardé (un entraînement).")

    cost = read_report("results_cost.csv")
    if cost is not None:
        st.subheader("Coût de chaque modèle")
        cost = cost.assign(interpretability=cost["interpretability"].map(
            lambda text: "élevée : un poids lisible par mot" if text.startswith("high") else "faible : demande une méthode d'explication"))
        st.dataframe(cost.rename(columns={"model": "Modèle", "inference_seconds_for_test_set": "Temps pour 875 messages (s)",
                                          "messages": "Messages", "size_kb": "Taille (Ko)", "parameters": "Paramètres",
                                          "interpretability": "Lisibilité"}), hide_index=True, width="stretch")

    prevalence = read_report("results_prevalence.csv")
    if prevalence is not None:
        st.subheader("Et si les arnaques étaient plus rares ?")
        pivot = prevalence.pivot(index="scam_share", columns="model", values="expected_precision").sort_index(ascending=False)
        pivot.index = [f"{share:.1%} d'arnaques".replace(".", ",") for share in pivot.index]
        st.dataframe(pivot.round(3), width="stretch")
        st.caption("Précision attendue avec le même rappel et le même taux de fausses alertes. Le jeu de données contient 17 % "
                   "d'arnaques : avec 1 % la précision baisse beaucoup, car les mêmes fausses alertes se répartissent sur bien moins de vraies arnaques.")

    near = read_report("results_near_duplicates.csv")
    if near is not None:
        st.subheader("Les arnaques proches de l'entraînement sont plus faciles")
        sub = near[near["cosine_cutoff"] == 0.8][["model", "scams_with_close_neighbour", "recall_close", "scams_without", "recall_without"]]
        st.dataframe(sub.rename(columns={"model": "Modèle", "scams_with_close_neighbour": "Arnaques avec un message proche",
                                         "recall_close": "Rappel (proche)", "scams_without": "Arnaques sans message proche",
                                         "recall_without": "Rappel (sans proche)"}), hide_index=True, width="stretch",
                     column_config={"Rappel (proche)": st.column_config.NumberColumn(format="%.3f"),
                                    "Rappel (sans proche)": st.column_config.NumberColumn(format="%.3f")})
        st.caption("Message proche : similarité de cosinus ≥ 0,8 avec un message d'entraînement. Le rappel mesuré sur ce jeu de données "
                   "est donc optimiste pour des arnaques d'un type nouveau.")

# ================================================================== PAGE : PARAMÈTRES
else:
    st.title("Paramètres et limites")
    model, vocab, threshold, max_len = get_network()
    st.markdown(f"""
<div class="card"><h4>Modèle principal</h4>
Type : <b>{'BiLSTM' if model.bidirectional else 'LSTM'}</b> (PyTorch) · vocabulaire : {len(vocab):,} mots ·
longueur maximale : {max_len} éléments · seuil de décision : {fr(threshold * 100, 1)} % de probabilité (choisi sur la validation).</div>
<div class="card"><h4>Comment lire le niveau de risque</h4>
Trois modèles analysent le message : le réseau récurrent, une régression logistique sur mots (TF-IDF) et un SVM sur groupes de caractères.
<b>Risque élevé</b> = les trois alertent, <b>risque moyen</b> = désaccord, <b>risque faible</b> = aucun n'alerte.
Ce n'est pas une probabilité calibrée.</div>
<div class="card"><h4>Comment sont construites les justifications</h4>
Chaque raison affichée est une fréquence <b>mesurée sur les 4 081 messages d'entraînement</b> (jamais sur le jeu de test) : rapport de vraisemblance
des indices (lien, téléphone, montant, vocabulaire de persuasion), mots discriminants par log-odds avec a priori de Dirichlet informatif,
décomposition exacte du score de la régression logistique, messages d'entraînement les plus proches. Méthodes et références :
« Analyse détaillée », section 4.6.</div>
<div class="card"><h4>Limites à connaître</h4>
SMS en anglais uniquement · un seul jeu de données principal (les modèles apprennent aussi son style : sur Smishtank, test externe, le réseau
détecte environ 86 % des arnaques contre 94 % sur Mendeley) · projet d'étude, pas un produit de sécurité.</div>
""", unsafe_allow_html=True)
    if st.button("Réinitialiser la session"):
        for key in ("analysis", "history", "sms"):
            st.session_state.pop(key, None)
        st.rerun()
