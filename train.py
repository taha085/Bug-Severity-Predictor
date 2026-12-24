"""
train.py
--------
SQA Project: AI-based Bug Severity Predictor

Step 2: Train ML models to predict bug severity (Critical / Major / Minor)
from the bug's text (summary + description).

Pipeline:
  1. TF-IDF vectorize the cleaned text
  2. Train two models: Logistic Regression and Random Forest
  3. Evaluate both (accuracy, precision/recall/F1, confusion matrix)
  4. Save the best model + vectorizer to disk for later predictions
"""

import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
)

CLEAN_PATH = "data/clean_bug_reports.csv"
MODEL_PATH = "models/severity_model.joblib"
VECTORIZER_PATH = "models/vectorizer.joblib"


def load_data():
    df = pd.read_csv(CLEAN_PATH)
    df = df.dropna(subset=["clean_text", "severity"])
    return df


def main():
    df = load_data()
    print(f"Training on {len(df)} bug reports\n")

    X_text = df["clean_text"]
    y = df["severity"]

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text, y, test_size=0.2, random_state=42, stratify=y
    )

    # ---- Step 1: TF-IDF vectorization ----
    vectorizer = TfidfVectorizer(
        max_features=8000,
        ngram_range=(1, 2),
        min_df=3,
    )
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", n_jobs=-1
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
        ),
    }

    results = {}
    best_name, best_model, best_f1 = None, None, -1

    for name, model in models.items():
        print(f"--- Training {name} ---")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average="macro")
        results[name] = (acc, macro_f1)

        print(f"Accuracy: {acc:.3f}   Macro F1: {macro_f1:.3f}")
        print(classification_report(y_test, y_pred, digits=3))
        print()

        if macro_f1 > best_f1:
            best_name, best_model, best_f1 = name, model, macro_f1

    print(f"Best model: {best_name} (Macro F1 = {best_f1:.3f})\n")

    # ---- Confusion matrix for the best model ----
    y_pred_best = best_model.predict(X_test)
    labels = sorted(y.unique(), key=lambda s: {"Critical": 0, "Major": 1, "Minor": 2}[s])
    cm = confusion_matrix(y_test, y_pred_best, labels=labels)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"Confusion Matrix - {best_name}")
    plt.tight_layout()
    plt.savefig("models/confusion_matrix.png", dpi=150)
    print("Saved confusion matrix -> models/confusion_matrix.png")

    # ---- Save best model + vectorizer ----
    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print(f"Saved model -> {MODEL_PATH}")
    print(f"Saved vectorizer -> {VECTORIZER_PATH}")

    # ---- Summary table ----
    print("\nModel comparison:")
    for name, (acc, f1_) in results.items():
        print(f"  {name:22s} Accuracy={acc:.3f}  MacroF1={f1_:.3f}")


if __name__ == "__main__":
    main()
