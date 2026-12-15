"""Task 3 - sort support tickets with TF-IDF + Naive Bayes."""
import re
import sys

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

CATEGORIES = ["billing", "installation", "no_connection", "slow_speed"]
DEFAULT_PATH = "data/tickets.csv"
USAGE = 'Usage: python tickets.py "<ticket text>"'


def clean_text(text):
    """Lowercase; keep only a-z, 0-9 and spaces; squeeze spaces; strip ends."""
    text = re.sub(r"[^a-z0-9 ]", " ", str(text).lower())
    return re.sub(r" +", " ", text).strip()


# AI-assisted (Claude), checked by me
def build_text_model():
    """TF-IDF on words and word pairs, then Multinomial Naive Bayes."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2))),
        ("nb", MultinomialNB(alpha=0.1)),
    ])


# AI-assisted (Claude), checked by me
def train_and_evaluate(df):
    """75/25 stratified split; fit on training rows only."""
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["category"], test_size=0.25,
        stratify=df["category"], random_state=42)
    model = build_text_model().fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, pred)), 3),
        "macro_f1": round(float(f1_score(y_test, pred, average="macro")), 3),
    }
    return model, metrics, X_test, y_test


# AI-assisted (Claude), checked by me
def top_words(model, category, n=5):
    """The n words/word pairs with the highest log-probability for a category."""
    nb = model.named_steps["nb"]
    words = model.named_steps["tfidf"].get_feature_names_out()
    row = nb.feature_log_prob_[list(nb.classes_).index(category)]
    ranked = sorted(zip(words, row), key=lambda pair: (-pair[1], pair[0]))
    return [str(word) for word, _ in ranked[:n]]


# AI-assisted (Claude), checked by me
def predict_ticket(model, text, min_confidence=0.5):
    """Return (category, probability); 'needs_human' when the model is unsure."""
    probs = model.predict_proba([text])[0]
    best = int(probs.argmax())
    confidence = float(probs[best])
    category = str(model.classes_[best])
    if confidence < min_confidence:
        category = "needs_human"
    return category, round(confidence, 2)


# AI-assisted (Claude), checked by me
def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    text = " ".join(args).strip()
    if not text:
        print(USAGE, file=sys.stderr)
        return 1

    df = pd.read_csv(DEFAULT_PATH)
    model = build_text_model().fit(df["text"], df["category"])  # all 240 tickets
    category, probability = predict_ticket(model, text)
    if category == "needs_human":
        print(f"{category} ({probability:.2f}) - send to a support agent")
    else:
        print(f"{category} ({probability:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())