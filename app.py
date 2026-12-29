import time
from pathlib import Path
import joblib
import streamlit as st

CLASSES = ["Business", "Entertainment", "Politics", "Sport", "Tech"]

st.set_page_config(page_title="CT052-3-M-NLP Classifier", layout="wide")
st.title("BBC News Topic Classifier")

vec_path = Path("models/tfidf_vectorizer.pkl")
clf_path = Path("models/classifier_model.pkl")

text = st.text_area("Paste news text", height=200)
if st.button("Predict"):
    if not text.strip():
        st.warning("Enter news text first.")
    elif not (vec_path.exists() and clf_path.exists()):
        st.info("Artifacts not found in models/. Add tfidf_vectorizer.pkl and classifier_model.pkl to run inference.")
    else:
        t0 = time.perf_counter()
        vec = joblib.load(vec_path)
        clf = joblib.load(clf_path)
        probs = clf.predict_proba(vec.transform([text]))[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000
        top_idx = int(probs.argmax())
        st.success(f"Predicted: {CLASSES[top_idx]} ({elapsed_ms:.2f} ms)")
        st.bar_chart({c: float(p) for c, p in zip(CLASSES, probs)})
