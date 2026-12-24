# AI-based Bug Severity Predictor

**SQA Course Project** — uses Machine Learning to predict the severity of a
software bug report (Critical / Major / Minor) from its text, to help
testers speed up bug triage.

## Dataset

Real-world bug reports collected from the Jira issue trackers of three
large open-source Apache projects (via the public
[GitBugs](https://github.com/av9ash/gitbugs) dataset):

| Project | Bug reports |
|---|---|
| Apache Spark | 20,275 |
| Apache Hadoop | 2,503 |
| Apache HBase | 5,403 |
| **Total** | **28,181** |

Each report's original Jira `Priority` (Blocker, Critical, Major, Minor,
Trivial) is mapped to 3 simplified severity classes:

| Original Priority | Mapped Severity |
|---|---|
| Blocker, Critical | **Critical** |
| Major | **Major** |
| Minor, Trivial | **Minor** |

## Pipeline

1. **`preprocess.py`** — combines bug `Summary` + `Description`, cleans the
   text (lowercase, removes code blocks/URLs/stopwords), maps priority →
   severity. Produces `data/clean_bug_reports.csv`.
2. **`train.py`** — vectorizes text with **TF-IDF** (unigrams + bigrams),
   trains and compares **Logistic Regression** and **Random Forest**
   classifiers (class-balanced for the imbalanced data), evaluates with
   accuracy / precision / recall / F1 / confusion matrix, and saves the
   best model to `models/`.
3. **`predict.py`** — command-line tool: type a new bug description, get
   the predicted severity + confidence scores.
4. **`app.py`** — Streamlit web UI with two modes:
   - **Single Bug Prediction**: type one bug description, get its severity
     + confidence bar chart + suggested priority/SLA + report quality score.
   - **Batch Defect Report**: upload a CSV/Excel file containing many bug
     reports at once — the app predicts severity for every row, plus four
     extra SQA features (see below), a summary chart, and a downloadable
     CSV of everything. A ready-to-try `sample_defect_report.csv` is included.
5. **`sqa_features.py`** — four extra SQA-focused features used by `app.py`:
   - **Duplicate Bug Detector** — flags bug reports that are highly similar
     (TF-IDF cosine similarity ≥ 60%) to another report in the same batch,
     so testers don't log the same bug twice.
   - **Bug Report Quality Checker** — scores each report 0-100 based on
     whether it has steps to reproduce, expected/actual result, environment
     info, and enough detail overall — flagging vague reports that need
     more information before triage.
   - **Module-wise Severity Dashboard** — groups predictions by
     module/component (if that column exists in the upload) and computes a
     weighted **Risk Score** (Critical×3 + Major×2 + Minor×1) to show which
     part of the system is the buggiest.
   - **Priority / SLA Estimator** — maps predicted severity to a suggested
     fix priority (P1/P2/P3) and turnaround time (24h / 3 days / 2 weeks),
     the way a real QA triage lead would bucket tickets.
6. **`bug_severity_predictor.ipynb`** — the full pipeline in one notebook
   with explanations, ideal for submission/demo.

## How to run

```bash
pip install -r requirements.txt

# 1. Clean the raw data
python3 preprocess.py

# 2. Train the models
python3 train.py

# 3a. Predict from command line
python3 predict.py "App crashes immediately on login with NullPointerException"

# 3b. OR launch the web UI (has single-bug AND batch-upload modes)
streamlit run app.py
# On Windows, if `streamlit`/`pip` aren't on PATH, use:
#   python -m pip install -r requirements.txt
#   python -m streamlit run app.py
```

To try the **batch mode**: open the app, go to the "📂 Upload Defect Report
(Batch)" tab, and upload `sample_defect_report.csv` (included in this
folder) — or your own CSV/Excel file with a text column such as
`description`, `summary` or `title`.

## Results (on held-out 20% test set)

| Model | Accuracy | Macro F1 |
|---|---|---|
| Logistic Regression | ~60.6% | ~0.45 |
| Random Forest | ~72.7% | ~0.45 |

> Note: the dataset is naturally imbalanced (most real bugs are "Major"),
> which is why accuracy alone doesn't tell the full story — the
> classification report and macro F1 score in `train.py`'s output show
> per-class performance. This is a realistic result for real-world,
> noisy bug-report text (not a synthetic dataset), which is more
> defensible in a viva/demo than an inflated 95%+ accuracy claim.

## SQA relevance

This tool demonstrates an **AI-powered bug triage assistant**: when a new
bug is logged, instead of a human manually deciding its severity, the
model gives an instant first estimate — speeding up the QA triage
workflow and acting as a sanity-check against mislabeled tickets.

## Folder structure

```
bug_severity_project/
├── data/
│   ├── raw_bug_reports.csv
│   └── clean_bug_reports.csv
├── models/
│   ├── severity_model.joblib
│   ├── vectorizer.joblib
│   └── confusion_matrix.png
├── preprocess.py
├── train.py
├── predict.py
├── app.py
├── sqa_features.py
├── sample_defect_report.csv
├── bug_severity_predictor.ipynb
├── requirements.txt
└── README.md
```
