"""
app.py - Streamlit UI for the Bug Severity Predictor
Run with: streamlit run app.py   (or: python -m streamlit run app.py)

Two modes:
  1. Single Bug Prediction  - type one bug description, get its severity
  2. Batch Defect Report    - upload a CSV/Excel file with many bug reports,
                              get severity predicted for ALL of them at once,
                              with a summary chart and a downloadable result file
"""

import io
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from preprocess import clean_text
from sqa_features import (
    find_duplicates,
    check_quality,
    module_severity_summary,
    estimate_priority,
)

MODEL_PATH = "models/severity_model.joblib"
VECTORIZER_PATH = "models/vectorizer.joblib"

# Common column names we try to auto-detect in an uploaded file
CANDIDATE_TEXT_COLUMNS = [
    "description", "Description", "bug_description", "Bug Description",
    "summary", "Summary", "title", "Title", "issue", "Issue",
    "text", "Text", "details", "Details",
]

st.set_page_config(page_title="Bug Severity Predictor", page_icon="🐞", layout="wide")


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


model, vectorizer = load_artifacts()


def predict_one(text: str):
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]
    conf = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(vec)[0]
        classes = model.classes_
        conf = dict(zip(classes, probs))
    return pred, conf


def predict_many(texts: pd.Series):
    cleaned = texts.fillna("").astype(str).apply(clean_text)
    vecs = vectorizer.transform(cleaned)
    preds = model.predict(vecs)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(vecs)
        classes = model.classes_
        confidences = probs.max(axis=1)
        return preds, confidences, classes, probs
    return preds, None, None, None


st.title("🐞 AI-Based Bug Severity Predictor")
st.caption(
    "Software Quality Assurance (SQA) project — predicts a bug's severity "
    "(Critical / Major / Minor) from its text, trained on real Jira bug "
    "reports from Apache Spark, Hadoop and HBase (28,181 reports)."
)

tab1, tab2 = st.tabs(["🔎 Single Bug Prediction", "📂 Upload Defect Report (Batch)"])

# ----------------------------------------------------------------------
# TAB 1: Single bug prediction
# ----------------------------------------------------------------------
with tab1:
    bug_text = st.text_area(
        "Enter a bug / issue description:",
        placeholder="e.g. App crashes immediately on login with NullPointerException",
        height=120,
        key="single_bug_text",
    )

    if st.button("Predict Severity", type="primary", key="single_predict_btn"):
        if not bug_text.strip():
            st.warning("Please enter a bug description first.")
        else:
            pred, conf = predict_one(bug_text)
            severity_colors = {"Critical": "🔴", "Major": "🟠", "Minor": "🟢"}
            st.subheader(f"{severity_colors.get(pred, '')} Predicted Severity: **{pred}**")

            if conf:
                st.write("Confidence breakdown:")
                for c, p in sorted(conf.items(), key=lambda x: -x[1]):
                    st.progress(float(p), text=f"{c}: {p*100:.1f}%")

            quality_df = check_quality(pd.Series([bug_text]))
            priority_df = estimate_priority(pd.Series([pred]), quality_df["Quality Score"])

            c1, c2, c3 = st.columns(3)
            c1.metric("📋 Report Quality", f"{quality_df['Quality Score'].iloc[0]}/100", quality_df["Quality Verdict"].iloc[0])
            c2.metric("🚦 Suggested Priority", priority_df["Suggested Priority"].iloc[0])
            c3.metric("⏱️ Suggested SLA", priority_df["Suggested SLA"].iloc[0])

            if priority_df["Needs Clarification First"].iloc[0] == "⚠️ Yes":
                st.warning(
                    "This report is quite vague (low quality score). Consider asking the "
                    "reporter for steps to reproduce and expected vs. actual result before "
                    "assigning it to a developer."
                )

# ----------------------------------------------------------------------
# TAB 2: Batch defect report upload
# ----------------------------------------------------------------------
with tab2:
    st.write(
        "Upload a **CSV or Excel file** containing a list of defect/bug reports "
        "(one row per bug). The tool will predict the severity of **every bug** "
        "in the file at once."
    )

    uploaded_file = st.file_uploader(
        "Upload defect report (.csv, .xlsx)", type=["csv", "xlsx", "xls"]
    )

    if uploaded_file is not None:
        try:
            if uploaded_file.name.lower().endswith(".csv"):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)
        except Exception as e:
            st.error(f"Could not read the file: {e}")
            df = None

        if df is not None and len(df) > 0:
            st.write(f"Loaded **{len(df)}** rows. Preview:")
            st.dataframe(df.head(5), use_container_width=True)

            # auto-detect the text column, else let the user pick one
            default_col = next(
                (c for c in CANDIDATE_TEXT_COLUMNS if c in df.columns), None
            )
            text_col = st.selectbox(
                "Which column contains the bug description text?",
                options=list(df.columns),
                index=list(df.columns).index(default_col) if default_col else 0,
            )

            if st.button("Predict Severity for All Bugs", type="primary"):
                with st.spinner(f"Predicting severity for {len(df)} bug reports..."):
                    preds, confidences, classes, probs = predict_many(df[text_col])

                results = df.copy()
                results["Predicted Severity"] = preds
                if confidences is not None:
                    results["Confidence (%)"] = (confidences * 100).round(1)

                # ---- SQA extra features ----
                quality_df = check_quality(df[text_col])
                dup_df = find_duplicates(df[text_col], vectorizer)
                priority_df = estimate_priority(pd.Series(preds), quality_df["Quality Score"])

                results = pd.concat(
                    [results.reset_index(drop=True), quality_df, dup_df, priority_df],
                    axis=1,
                )

                st.success("Done! Severity predicted for all bug reports.")

                # ---- Summary chart ----
                counts = pd.Series(preds).value_counts().reindex(
                    ["Critical", "Major", "Minor"]
                ).fillna(0)

                col1, col2 = st.columns([1, 2])
                with col1:
                    st.metric("🔴 Critical", int(counts.get("Critical", 0)))
                    st.metric("🟠 Major", int(counts.get("Major", 0)))
                    st.metric("🟢 Minor", int(counts.get("Minor", 0)))
                with col2:
                    fig, ax = plt.subplots()
                    colors = {"Critical": "#e74c3c", "Major": "#f39c12", "Minor": "#2ecc71"}
                    counts.plot(
                        kind="bar", ax=ax,
                        color=[colors.get(s, "#999") for s in counts.index],
                    )
                    ax.set_ylabel("Number of bugs")
                    ax.set_title("Bug Severity Distribution")
                    st.pyplot(fig)

                # ---- Full results table ----
                st.write("### Full results")
                st.dataframe(results, use_container_width=True)

                # ---- Duplicate bug alerts ----
                n_dups = (dup_df["Possible Duplicate"] == "⚠️ Yes").sum()
                if n_dups > 0:
                    st.write("### 🔁 Possible Duplicate Bugs")
                    st.warning(
                        f"{n_dups} bug report(s) look very similar to another report "
                        f"already in this file (cosine similarity ≥ 60%). Review these "
                        f"before logging them as separate tickets."
                    )
                    st.dataframe(
                        results.loc[dup_df["Possible Duplicate"] == "⚠️ Yes",
                                    [text_col, "Predicted Severity", "Possible Duplicate",
                                     "Most Similar To Row", "Similarity (%)"]],
                        use_container_width=True,
                    )
                else:
                    st.write("### 🔁 Duplicate Check")
                    st.info("No likely duplicate bug reports found in this batch. ✅")

                # ---- Report quality summary ----
                st.write("### 📋 Bug Report Quality Check")
                poor_count = (quality_df["Quality Verdict"] == "🔴 Poor / vague report").sum()
                avg_quality = quality_df["Quality Score"].mean()
                qc1, qc2 = st.columns(2)
                qc1.metric("Average Report Quality", f"{avg_quality:.0f}/100")
                qc2.metric("Poor / Vague Reports", int(poor_count))
                if poor_count > 0:
                    st.dataframe(
                        results.loc[quality_df["Quality Verdict"] == "🔴 Poor / vague report",
                                    [text_col, "Quality Score", "Quality Verdict"]],
                        use_container_width=True,
                    )

                # ---- Module-wise severity dashboard ----
                module_col_candidates = [c for c in df.columns if c.lower() in
                                          ("module", "component", "area", "feature")]
                if module_col_candidates:
                    st.write("### 🧩 Module-wise Severity Dashboard")
                    mod_col = module_col_candidates[0]
                    summary = module_severity_summary(results, mod_col)
                    st.dataframe(summary, use_container_width=True)

                    fig2, ax2 = plt.subplots()
                    summary[["Critical", "Major", "Minor"]].plot(
                        kind="barh", stacked=True, ax=ax2,
                        color=["#e74c3c", "#f39c12", "#2ecc71"],
                    )
                    ax2.set_xlabel("Number of bugs")
                    ax2.set_title("Severity Breakdown by Module (sorted by risk)")
                    ax2.invert_yaxis()
                    st.pyplot(fig2)
                    st.caption(
                        "Risk Score = (Critical×3 + Major×2 + Minor×1) — higher means "
                        "that module needs more QA attention."
                    )

                # ---- Download button ----
                csv_buffer = io.StringIO()
                results.to_csv(csv_buffer, index=False)
                st.download_button(
                    "⬇️ Download results as CSV",
                    data=csv_buffer.getvalue(),
                    file_name="bug_severity_predictions.csv",
                    mime="text/csv",
                )
        elif df is not None:
            st.warning("The uploaded file appears to be empty.")

    with st.expander("ℹ️ What format should my file be in?"):
        st.write(
            """
            Any CSV or Excel file works, as long as **one column contains the
            bug's text description** (e.g. a column named `description`,
            `summary`, or `title`). Other columns (bug ID, reporter, date,
            module, etc.) are kept as-is in the results — only the
            `Predicted Severity` and `Confidence` columns are added.

            Example:

            | id | description | reporter |
            |----|--------------|----------|
            | 1  | App crashes on login | Ali |
            | 2  | Button color is wrong on settings page | Sara |
            """
        )

st.divider()
with st.expander("ℹ️ About this project"):
    st.write(
        """
        This tool helps QA teams triage new bug reports faster by predicting
        severity directly from the bug's text, using a model trained on real
        bug reports pulled from the Jira trackers of three large Apache
        open-source projects (via the public GitBugs dataset on GitHub).

        **Pipeline:** Text cleaning → TF-IDF vectorization (1-2 grams) →
        class-balanced Logistic Regression / Random Forest (best one kept).
        """
    )
