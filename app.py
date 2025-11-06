# %%writefile app.py

import streamlit as st
import joblib
import numpy as np
import emoji
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sentence_transformers import SentenceTransformer
import pandas as pd

# load artifacts
model        = joblib.load("hybrid_lgbm_model.joblib")
tfidf_vectorizer = joblib.load("tfidf_vectorizer.joblib")
svd_reducer  = joblib.load("svd_reducer.joblib")
scaler       = joblib.load("scaler.joblib")
label_map    = joblib.load("label_map.joblib")
embedder     = SentenceTransformer("all-MiniLM-L6-v2")
vader        = SentimentIntensityAnalyzer()

st.set_page_config(page_title="Hybrid Tone Detector", layout="centered")
st.title("🧠 Hybrid Tuned LightGBM — Tone Recognition")

def lexicon_features(text):
    t = str(text).strip()
    vs = vader.polarity_scores(t)

    neg_count = sum(w in {"not","no","never"} for w in t.lower().split())
    excl = t.count("!")
    ques = t.count("?")
    caps_ratio = sum(1 for c in t if c.isupper()) / (len(t)+1e-6)
    elongated = len([m.group(0) for m in __import__("re").finditer(r"(.)\1{2,}", t)])
    contrast = int(any(k in t.lower() for k in ["but","however","though"]))
    emojis = emoji.emoji_count(t)
    emoji_sent = sum(1 if ch in emoji.EMOJI_DATA and emoji.EMOJI_DATA[ch].get("sentiment", 0) > 0
                     else -1 for ch in t if ch in emoji.EMOJI_DATA)
    ellipsis = int("..." in t)
    quotes = int('"' in t or "'" in t)

    return np.array([
        vs["compound"], vs["pos"], vs["neu"], vs["neg"],
        neg_count, excl, ques, caps_ratio,
        elongated, contrast, emojis, emoji_sent,
        ellipsis, quotes
    ], dtype=float)

def make_features(texts):
    emb  = embedder.encode(texts, convert_to_numpy=True)
    tfidf = tfidf_vectorizer.transform(texts)
    svd   = svd_reducer.transform(tfidf)
    lex   = np.vstack([lexicon_features(t) for t in texts])
    lex   = scaler.transform(lex)
    return np.hstack([emb, svd, lex])

txt = st.text_area("Enter text:", height=140)
if st.button("Analyze Tone"):
    if not txt.strip():
        st.warning("Please enter a sentence.")
    else:
        X = make_features([txt])
        probs = model.predict(X)[0]
        pred = int(np.argmax(probs))
        st.markdown(f"### 🎯 Tone: **{label_map[pred].capitalize()}**")
        st.write({k: float(v) for k, v in zip(label_map.values(), probs)})

st.divider()
st.subheader("📂 Batch (CSV with a column named `text`)")
file = st.file_uploader("Upload CSV", type=["csv"])
if file:
    df = pd.read_csv(file)
    if "text" in df.columns:
        X = make_features(df["text"].astype(str).tolist())
        preds = model.predict(X).argmax(axis=1)
        df["predicted_label"] = [label_map[int(p)] for p in preds]
        st.dataframe(df.head())
        st.download_button("⬇️ Download predictions", df.to_csv(index=False), "predictions.csv")
    else:
        st.error("CSV must contain a `text` column.")

