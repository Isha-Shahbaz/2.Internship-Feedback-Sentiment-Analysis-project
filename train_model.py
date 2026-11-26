"""Train an NLP sentiment classifier using the bundled demonstration feedback dataset."""
from pathlib import Path
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "feedback_dataset.csv"
MODEL_FILE = ROOT / "sentiment_model.joblib"

def main():
    data = pd.read_csv(DATA)
    X, y = data["feedback_text"], data["sentiment"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english",
                                  ngram_range=(1, 2))),
        ("classifier", LogisticRegression(max_iter=1200, random_state=42))
    ])
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("Accuracy:", round(accuracy_score(y_test, y_pred), 3))
    print("\nClassification report:\n", classification_report(y_test, y_pred))
    print("Confusion matrix (class order):", model.classes_.tolist())
    print(confusion_matrix(y_test, y_pred))

    joblib.dump(model, MODEL_FILE)
    print(f"\nSaved model to: {MODEL_FILE}")

if __name__ == "__main__":
    main()
