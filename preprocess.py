"""
preprocess.py
--------------
SQA Project: AI-based Bug Severity Predictor

Step 1: Load raw bug reports and clean them.
- Combine Summary + Description into one text field
- Clean text (lowercase, remove code blocks / URLs / punctuation / stopwords)
- Map Jira's 5 priority levels -> 3 simple severity classes:
      Blocker, Critical   -> "Critical"
      Major                -> "Major"
      Minor, Trivial        -> "Minor"
"""

import re
import pandas as pd

RAW_PATH = "data/raw_bug_reports.csv"
CLEAN_PATH = "data/clean_bug_reports.csv"

PRIORITY_TO_SEVERITY = {
    "Blocker": "Critical",
    "Critical": "Critical",
    "Major": "Major",
    "Minor": "Minor",
    "Trivial": "Minor",
}

STOPWORDS = set("""
a an the is are was were be been being this that these those i you he she it we they
of to in on for with at by from as and or but if so than then too very can could should
would will just not no nor do does did doing have has had having
""".split())


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    # remove Jira/code blocks like {code}...{code}
    text = re.sub(r"\{code.*?\}.*?\{code\}", " ", text, flags=re.DOTALL)
    # remove URLs
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    # remove stack-trace-ish file paths
    text = re.sub(r"[\\/][\w\-.]+[\\/][\w\-./]+", " ", text)
    # keep only letters and spaces
    text = re.sub(r"[^a-z\s]", " ", text)
    # collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    # remove stopwords & very short tokens
    words = [w for w in text.split() if w not in STOPWORDS and len(w) > 2]
    return " ".join(words)


def main():
    df = pd.read_csv(RAW_PATH)
    print(f"Loaded {len(df)} raw rows")

    # combine summary + description
    df["Description"] = df["Description"].fillna("")
    df["Summary"] = df["Summary"].fillna("")
    df["text_raw"] = df["Summary"] + ". " + df["Description"]

    # map priority -> severity (drop rows with unknown priority)
    df = df[df["Priority"].isin(PRIORITY_TO_SEVERITY.keys())].copy()
    df["severity"] = df["Priority"].map(PRIORITY_TO_SEVERITY)

    # clean text
    df["clean_text"] = df["text_raw"].apply(clean_text)

    # drop rows that became empty after cleaning, and cap very long descriptions
    df = df[df["clean_text"].str.len() > 10].copy()
    df["clean_text"] = df["clean_text"].str.slice(0, 3000)

    out = df[["clean_text", "severity", "project"]]
    out.to_csv(CLEAN_PATH, index=False)

    print(f"Saved {len(out)} cleaned rows -> {CLEAN_PATH}")
    print("\nSeverity class distribution:")
    print(out["severity"].value_counts())


if __name__ == "__main__":
    main()
