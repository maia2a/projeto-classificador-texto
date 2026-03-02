import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import joblib
from pathlib import Path


MODEL_PATH = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH.mkdir(exist_ok=True)

def create_sample_data():
    texts = [
        "I love this!", "Amazing product!", "Great quality!",
        "Terrible experience.", "Not good at all.", "Waste of money.",
        "Excellent service.", "Very happy with this purchase.",
        "Awful service.", "Would not recommend."
    ]
    labels = [
        "positive", "positive", "positive",
        "negative", "negative", "negative",
        "positive", "positive",
        "negative", "negative"
    ]
    if len(texts) != len(labels):
        raise ValueError(f"Mismatch: {len(texts)} texts but {len(labels)} labels.")
    return pd.DataFrame({"text": texts, "label": labels})

def train_and_save_model():
    df = create_sample_data()
    X = df["text"]
    y = df["label"]

    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(stop_words='english')),
        ('clf', MultinomialNB())
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pipeline.fit(X_train, y_train)

    accuracy = pipeline.score(X_test, y_test)
    print(f"Accuracy: {accuracy:.2f}")

    joblib.dump(pipeline, MODEL_PATH / "model.pkl")
    print(f"Model saved to {MODEL_PATH / 'model.pkl'}")

if __name__ == "__main__":
    train_and_save_model()