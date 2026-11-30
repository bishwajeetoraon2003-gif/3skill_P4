import html
from pathlib import Path
import joblib
import streamlit as st
import numpy as np


ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"


@st.cache_resource
def load_models():
    models = {
        "sentiment": joblib.load(MODELS / "sentiment_pipeline.pkl"),
        "complaint_type": joblib.load(MODELS / "complaint_type_pipeline.pkl"),
        "priority": joblib.load(MODELS / "priority_pipeline.pkl"),
    }
    if (MODELS / "priority_ann.keras").exists():
        from tensorflow import keras
        models["priority_ann"] = keras.models.load_model(MODELS / "priority_ann.keras")
        models["priority_tfidf"] = joblib.load(MODELS / "priority_tfidf_ann.pkl")
        models["priority_encoder"] = joblib.load(MODELS / "priority_label_encoder.pkl")
    return models


def confidence(model, text):
    probabilities = getattr(model, "predict_proba", None)
    if probabilities is None:
        try:
            from scipy.special import softmax
            scores = model.decision_function([text])
            values = softmax(scores if scores.ndim == 1 else scores, axis=1)
            if scores.ndim == 1:
                return 1.0
            return float(values.max())
        except Exception:
            return None
    return float(probabilities([text]).max())


st.set_page_config(page_title="Customer Feedback Analyzer", page_icon="AI", layout="centered")
st.title("CUSTOMER FEEDBACK ANALYZER")
st.write("Enter a customer review or complaint to classify its sentiment, complaint type, and priority.")

feedback = st.text_area("Customer feedback", height=180,
                        placeholder="Example: The product arrived late and the package was damaged...")

if st.button("ANALYZE", type="primary", use_container_width=True):
    if not feedback.strip():
        st.warning("Please enter customer feedback.")
    else:
        try:
            models = load_models()
            outputs = {
                "Sentiment": models["sentiment"].predict([feedback])[0],
                "Complaint Type": models["complaint_type"].predict([feedback])[0],
            }
            if "priority_ann" in models:
                features = models["priority_tfidf"].transform([feedback])
                priority_id = int(models["priority_ann"].predict(features.toarray(), verbose=0).argmax(axis=1)[0])
                outputs["Priority"] = models["priority_encoder"].inverse_transform([priority_id])[0]
            else:
                outputs["Priority"] = models["priority"].predict([feedback])[0]
            st.subheader("Analysis Result")
            c1, c2, c3 = st.columns(3)
            c1.metric("Sentiment", html.unescape(str(outputs["Sentiment"])))
            c2.metric("Complaint Type", html.unescape(str(outputs["Complaint Type"])))
            c3.metric("Priority", html.unescape(str(outputs["Priority"])))

            confidences = []
            for name, model in models.items():
                value = confidence(model, feedback)
                if value is not None:
                    confidences.append(value)
            if confidences:
                st.caption(f"Mean model confidence: {sum(confidences) / len(confidences):.1%}")
        except FileNotFoundError:
            st.error("Models are missing. Run `python train_models.py` before starting the app.")
