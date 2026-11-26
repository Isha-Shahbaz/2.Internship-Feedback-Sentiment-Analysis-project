"""Predict sentiment of one feedback comment using the trained model."""
from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "sentiment_model.joblib"

def main():
    if not MODEL_FILE.exists():
        print("Model is not trained yet. Run: python train_model.py")
        return
    model = joblib.load(MODEL_FILE)
    comment = input("Enter internship feedback: ").strip()
    if not comment:
        print("Please enter some text.")
        return
    prediction = model.predict([comment])[0]
    print("Predicted sentiment:", prediction)
    # Probabilities are model confidence estimates, not guaranteed truth.
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba([comment])[0]
        print("Class probabilities:")
        for label, probability in zip(model.classes_, probs):
            print(f"  {label}: {probability:.1%}")

if __name__ == "__main__":
    main()
