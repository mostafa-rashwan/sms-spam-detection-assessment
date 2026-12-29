"""Thin Streamlit client over ``spamdetect.predict`` (presentation only)."""

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))  # the hosted app installs requirements.txt, not this package

from spamdetect.predict import SpamClassifier  # noqa: E402

MODEL_DIR = ROOT / "models"
EXAMPLES = {
    "Prize scam": "WINNER!! You have won a £1000 prize. Call 09061701461 now to claim.",
    "Chat with a friend": "Ok see you at the station at 6, bring the umbrella.",
    "Bank code (known mistake)": "Your Barclays code is 482913. Do not share it. If you did not "
                                 "request this, call 0345 734 5345.",
}
MODEL_NAMES = {
    "multinomial_nb": "Multinomial Naive Bayes", "complement_nb": "Complement Naive Bayes",
    "logreg": "Logistic Regression", "linear_svm": "Linear SVM", "random_forest": "Random Forest",
}

TOKEN_NAMES = {
    "urltoken": "[link]", "emailtoken": "[email]", "phonetoken": "[phone number]",
    "currencytoken": "[amount of money]", "numbertoken": "[number]",
}


@st.cache_resource
def get_classifier() -> SpamClassifier:
    return SpamClassifier.load(MODEL_DIR)


def use_example(text: str) -> None:
    st.session_state["text"] = text


def word_influence(clf: SpamClassifier, text: str, count: int = 5) -> list[tuple[str, float]]:
    """The strongest words and word pairs; letter groups such as "eto" mean nothing to a reader."""
    words = []
    for name, weight in clf.explain(text, top_k=clf.max_length * 10):
        if name.startswith("word__"):
            label = name.removeprefix("word__")
            for token, meaning in TOKEN_NAMES.items():
                label = label.replace(token, meaning)
            words.append((label, weight))
    return words[:count]


st.set_page_config(page_title="SMS spam check")
st.title("SMS spam check")
st.write("Paste an English text message to see whether the model reads it as spam, and why.")

try:
    clf = get_classifier()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

meta = clf.metadata
test = meta["test_metrics"]
with st.sidebar:
    st.header("About the model")
    st.write(f"{MODEL_NAMES[meta['model_name']]}, trained {meta['created_at'][:10]}.")
    st.write(f"On {test['tp'] + test['fn'] + test['tn'] + test['fp']:,} messages kept out of training:")
    st.write(f"- caught {test['tp']} of {test['tp'] + test['fn']} spam messages\n"
             f"- wrongly flagged {test['fp']} of {test['fp'] + test['tn']} normal messages")
    st.write("The training messages are from the UK and Singapore, collected by 2011. "
             "Newer kinds of spam may be missed.")

st.write("Try an example, or write your own:")
with st.container(horizontal=True):
    for label, example in EXAMPLES.items():
        st.button(label, on_click=use_example, args=(example,))

text = st.text_area("Message", key="text", height=140, max_chars=clf.max_length)

if st.button("Check message", type="primary"):
    try:
        result = clf.predict(text)
    except ValueError:
        st.warning("Write or paste a message first.")
    else:
        st.subheader("Spam" if result["label"] == "spam" else "Not spam")
        st.progress(result["spam_probability"],
                    text=f"Spam score {result['spam_probability']:.2f}. "
                         f"Messages from {result['threshold']:.2f} up are marked as spam.")
        top = word_influence(clf, text)
        if top:
            st.write("Words that influenced the score most:")
            st.table({"Part of the message": [label for label, _ in top],
                      "Pushes towards": ["spam" if v > 0 else "not spam" for _, v in top],
                      "Strength": [f"{abs(v):.2f}" for _, v in top]})
