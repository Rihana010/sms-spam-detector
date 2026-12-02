from pathlib import Path

import joblib 
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"
TOP_K = 5

st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="🛡️",
    layout="centered",
    }

    

@st.cache_resource
def load_model(model_path):
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError("Trained model not found.")
    try:
        return joblib.load(path)
    except Exception as error:
        raise RuntimeError(f"Could not load the model: {error}") from error


def top_word_contributions(model, message, k):
    """Return (spam_words, ham_words), each a list of (word, score)."""
    vectorizer = model.steps[0][1]
    clf = model.steps[-1][1]

    features = vectorizer.transform([message]).toarray()[0]
    contributions = features * clf.coef_[0]
    names = vectorizer.get_feature_names_out()

    present = [i for i in range(len(features)) if features[i] > 0]
    ranked = sorted(present, key=lambda i: contributions[i])

    ham_words = [
        (names[i], contributions[i])
        for i in ranked
        if contributions[i] < 0
    ][:k]
    spam_words = [
        (names[i], contributions[i])
        for i in reversed(ranked)
        if contributions[i] > 0
    ][:k]
    return spam_words, ham_words


def show_words(title, words):
    st.write(f"**{title}**")
    if not words:
        st.write("None")
    for word, score in words:
        st.write(f"{word}: {score:+.2f}")


st.title("SMS Spam Detector")
st.write("Analyze suspicious SMS messages using machine learning.")
st.info("Paste an SMS message below to check whether it looks like spam.")

try:
    model = load_model(str(MODEL_PATH))
except FileNotFoundError:
    st.error("The trained model is missing.")
    st.markdown(
        """
### How to fix this

Open your project terminal and run:

```bash
python get_data.py
python train.py
```

This downloads the dataset and trains the model.
"""
    )
    st.stop()
except RuntimeError as error:
    st.error(str(error))
    st.stop()

message = st.text_area("Message")

if st.button("Check"):
    if not message.strip():
        st.warning("Paste a message first.")
    else:
        spam_prob = model.predict_proba([message])[0][1]
        st.metric("Spam probability", f"{spam_prob:.0%}")

        spam_words, ham_words = top_word_contributions(model, message, TOP_K)

        col1, col2 = st.columns(2)
        with col1:
            show_words("Pushing toward spam", spam_words)
        with col2:
            show_words("Pushing toward ham", ham_words)
