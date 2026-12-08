import re

import joblib
import nltk
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

st.set_page_config(page_title="Hotel Review Aspect Classifier", page_icon="🏨")

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)


# Load the saved model and TF-IDF vectorizer (only once)
@st.cache_resource
def load_files():
    model = joblib.load("model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    return model, vectorizer


model, vectorizer = load_files()

# Same cleaning steps as in the notebook
stop_words = set(stopwords.words("english")) - {"not", "no", "nor"}
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    words = [lemmatizer.lemmatize(w) for w in words]
    return " ".join(words)


# ---------- Page ----------
st.title("🏨 Hotel Review Aspect Classifier")
st.write(
    "Type a hotel review sentence. The model will tell you which aspect "
    "of the hotel the sentence is about."
)
st.caption("Aspects: " + ", ".join(model.classes_))

review = st.text_area(
    "Enter a hotel review sentence:",
    placeholder="Example: The staff were very friendly and helpful",
    height=120,
)

if st.button("Predict"):
    if review.strip() == "":
        st.warning("Please type a review first.")
    else:
        cleaned = clean_text(review)
        if cleaned.strip() == "":
            st.warning("Please write a longer sentence with real words.")
        else:
            numbers = vectorizer.transform([cleaned])
            prediction = model.predict(numbers)[0]
            probabilities = model.predict_proba(numbers)[0]

            st.success("Predicted aspect: " + prediction)

            scores = pd.DataFrame(
                {"Aspect": model.classes_, "Confidence": probabilities}
            ).sort_values("Confidence", ascending=False)

            st.subheader("Confidence scores")
            st.bar_chart(scores.set_index("Aspect"))
            scores["Confidence"] = (scores["Confidence"] * 100).round(1).astype(str) + " %"
            st.table(scores.reset_index(drop=True))
