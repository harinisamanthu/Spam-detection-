"""
Spam Mail Detector using Naive Bayes and TF-IDF
"""

import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns


# ── Data Loading ────────────────────────────────────────────────────────────

def load_data(filepath: str) -> pd.DataFrame:
    """Load dataset from CSV. Expects 'label' and 'message' columns."""
    df = pd.read_csv(filepath, encoding="latin-1")

    # Handle common SMS Spam Collection format
    if "v1" in df.columns and "v2" in df.columns:
        df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "message"})

    df["label"] = df["label"].map({"ham": 0, "spam": 1})
    df.dropna(inplace=True)
    return df


# ── Preprocessing ────────────────────────────────────────────────────────────

def preprocess(df: pd.DataFrame):
    """Split data and vectorize text using TF-IDF."""
    X = df["message"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=5000,
        ngram_range=(1, 2)
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    return X_train_tfidf, X_test_tfidf, y_train, y_test, vectorizer


# ── Training ─────────────────────────────────────────────────────────────────

def train_model(X_train, y_train, model_type: str = "naive_bayes"):
    """Train a Naive Bayes or Logistic Regression classifier."""
    if model_type == "logistic_regression":
        model = LogisticRegression(max_iter=1000, random_state=42)
    else:
        model = MultinomialNB()

    model.fit(X_train, y_train)
    return model


# ── Evaluation ───────────────────────────────────────────────────────────────

def evaluate_model(model, X_test, y_test):
    """Print accuracy, classification report, and plot confusion matrix."""
    y_pred = model.predict(X_test)

    print(f"\n✅ Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Ham", "Spam"]))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Ham", "Spam"],
        yticklabels=["Ham", "Spam"]
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/confusion_matrix.png", dpi=150)
    plt.show()
    print("🖼️  Confusion matrix saved to outputs/confusion_matrix.png")


# ── Persistence ──────────────────────────────────────────────────────────────

def save_model(model, vectorizer, model_dir: str = "models"):
    """Save trained model and vectorizer to disk."""
    os.makedirs(model_dir, exist_ok=True)
    with open(f"{model_dir}/spam_model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open(f"{model_dir}/tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    print(f"💾 Model and vectorizer saved to '{model_dir}/'")


def load_model(model_dir: str = "models"):
    """Load saved model and vectorizer."""
    with open(f"{model_dir}/spam_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(f"{model_dir}/tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer


# ── Prediction ───────────────────────────────────────────────────────────────

def predict(text: str, model=None, vectorizer=None) -> str:
    """Predict whether a single email/message is spam or ham."""
    if model is None or vectorizer is None:
        model, vectorizer = load_model()

    vec = vectorizer.transform([text])
    label = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0]

    result = "🚨 SPAM" if label == 1 else "✅ HAM"
    confidence = prob[label] * 100
    print(f"\nMessage : {text[:80]}...")
    print(f"Result  : {result}  (confidence: {confidence:.1f}%)")
    return result


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    DATA_PATH = "data/spam.csv"

    print("📥 Loading data...")
    df = load_data(DATA_PATH)
    print(f"   Dataset shape: {df.shape}")
    print(f"   Spam: {df['label'].sum()} | Ham: {(df['label'] == 0).sum()}")

    print("\n🔧 Preprocessing...")
    X_train, X_test, y_train, y_test, vectorizer = preprocess(df)

    print("\n🏋️  Training Naive Bayes model...")
    model = train_model(X_train, y_train, model_type="naive_bayes")

    print("\n📈 Evaluating...")
    evaluate_model(model, X_test, y_test)

    save_model(model, vectorizer)

    # Quick demo predictions
    samples = [
        "Congratulations! You've won a $1000 gift card. Click here to claim now!",
        "Hey, are we still meeting for lunch tomorrow at noon?",
        "URGENT: Your account has been compromised. Verify immediately.",
        "Can you send me the report by end of day?",
    ]
    print("\n🔍 Sample Predictions:")
    for msg in samples:
        predict(msg, model, vectorizer)
