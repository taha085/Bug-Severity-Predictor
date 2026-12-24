"""
predict.py
----------
SQA Project: AI-based Bug Severity Predictor

Load the trained model + vectorizer and predict the severity
(Critical / Major / Minor) of a new bug report typed by the user.

Usage:
    python3 predict.py
    (then type a bug description when prompted)
"""

import sys
import joblib
from preprocess import clean_text

MODEL_PATH = "models/severity_model.joblib"
VECTORIZER_PATH = "models/vectorizer.joblib"


def load_pipeline():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


def predict_severity(text: str, model, vectorizer):
    cleaned = clean_text(text)
    X = vectorizer.transform([cleaned])
    pred = model.predict(X)[0]

    # probability / confidence per class, if the model supports it
    proba_line = ""
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        classes = model.classes_
        pairs = sorted(zip(classes, probs), key=lambda p: -p[1])
        proba_line = "  |  ".join(f"{c}: {p*100:.1f}%" for c, p in pairs)

    return pred, proba_line


def main():
    model, vectorizer = load_pipeline()

    print("=" * 60)
    print(" AI Bug Severity Predictor  (type 'quit' to exit)")
    print("=" * 60)

    # allow passing the bug text directly as a command-line arg
    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
        pred, proba = predict_severity(text, model, vectorizer)
        print(f"\nBug report: {text}")
        print(f"Predicted severity: {pred}")
        print(f"Confidence: {proba}")
        return

    while True:
        text = input("\nEnter bug title/description: ").strip()
        if text.lower() in ("quit", "exit", ""):
            break
        pred, proba = predict_severity(text, model, vectorizer)
        print(f"-> Predicted severity: {pred}")
        print(f"   Confidence: {proba}")


if __name__ == "__main__":
    main()
