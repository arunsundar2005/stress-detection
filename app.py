# stress_app.py
import streamlit as st
import joblib
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
import re
import string

# --------------------------
# 🔹 Load model and vectorizer
# --------------------------
model = joblib.load("stress_svm_model_linear.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")  

# --------------------------
# 🔹 Text cleaning
# --------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(f"[{string.punctuation}]", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# --------------------------
# 🔹 Streamlit UI
# --------------------------
st.set_page_config(page_title="Stress Detector", page_icon="💭")

st.title("Stress Level Detection from Text")
st.write("Enter a sentence, and the model will predict if it shows **stress** or **no stress**.")

# Text input
user_input = st.text_area("📝 Enter text here:")

if st.button("Analyze"):
    if user_input.strip():
        clean_input = clean_text(user_input)
        X_input = vectorizer.transform([clean_input])
        pred = model.predict(X_input)[0]
        
        if pred == 1:
            st.error("😟 The text indicates **STRESS**.")
        else:
            st.success("😊 The text indicates **NO STRESS**.")
    else:
        st.warning("Please enter some text to analyze.")
