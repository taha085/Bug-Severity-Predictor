"""
sqa_features.py
-----------------
Extra Software Quality Assurance (SQA) helper features for the Bug Severity
Predictor project:

1. Duplicate Bug Detector     - flags bug reports that look very similar to
                                 another report already in the same batch
                                 (cosine similarity on TF-IDF vectors).
2. Bug Report Quality Checker - scores how "complete" a bug report is, based
                                 on presence of common defect-report
                                 elements (steps to reproduce, expected vs
                                 actual result, environment info, etc.) and
                                 basic length.
3. Module-wise Severity Summary - groups predictions by module/component and
                                 shows which module has the most Critical/
                                 Major bugs (a classic defect-density view).
4. Priority / SLA Estimator    - maps predicted severity (+ a quality
                                 penalty) to a suggested fix priority and a
                                 recommended turnaround time, the way QA
                                 teams triage real tickets.
"""

import re
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


# ----------------------------------------------------------------------
# 1. Duplicate Bug Detector
# ----------------------------------------------------------------------
def find_duplicates(texts: pd.Series, vectorizer, threshold: float = 0.6):
    """
    For each bug report, find the most similar OTHER report in the same
    batch. If similarity >= threshold, flag it as a possible duplicate.

    Returns a DataFrame with columns: is_possible_duplicate, most_similar_row,
    similarity_score (0-100).
    """
    cleaned = texts.fillna("").astype(str)
    vecs = vectorizer.transform(cleaned)
    sim_matrix = cosine_similarity(vecs)
    np.fill_diagonal(sim_matrix, 0)  # don't match a report against itself

    best_match_idx = sim_matrix.argmax(axis=1)
    best_scores = sim_matrix.max(axis=1)

    is_dup = best_scores >= threshold
    # row numbers are 1-based for readability (row 1 = first bug report)
    most_similar_row = best_match_idx + 1

    return pd.DataFrame({
        "Possible Duplicate": np.where(is_dup, "⚠️ Yes", "No"),
        "Most Similar To Row": np.where(is_dup, most_similar_row, None),
        "Similarity (%)": (best_scores * 100).round(1),
    })


# ----------------------------------------------------------------------
# 2. Bug Report Quality / Completeness Checker
# ----------------------------------------------------------------------
QUALITY_SIGNALS = {
    "steps_to_reproduce": r"\bstep|\breproduce|\bto reproduce|\bhow to\b",
    "expected_result": r"\bexpected\b",
    "actual_result": r"\bactual\b|\bobserved\b",
    "environment_info": r"\bversion\b|\bos\b|\bbrowser\b|\bdevice\b|\benvironment\b",
    "error_details": r"\berror\b|\bexception\b|\bstack trace\b|\bcode\s?\d",
}


def check_quality(texts: pd.Series):
    """
    Gives each bug report a 'completeness score' out of 100 based on:
      - length of the description (very short reports are penalized)
      - presence of common defect-report elements (steps to reproduce,
        expected/actual result, environment info, error details)

    This mirrors a real SQA checklist for what makes a bug report usable.
    """
    rows = []
    for text in texts.fillna("").astype(str):
        lower = text.lower()
        word_count = len(lower.split())

        signals_found = {
            name: bool(re.search(pattern, lower))
            for name, pattern in QUALITY_SIGNALS.items()
        }
        signal_score = sum(signals_found.values()) / len(QUALITY_SIGNALS) * 70

        if word_count >= 25:
            length_score = 30
        elif word_count >= 12:
            length_score = 18
        elif word_count >= 6:
            length_score = 8
        else:
            length_score = 0

        total = round(signal_score + length_score)
        total = min(total, 100)

        if total >= 70:
            verdict = "✅ Good"
        elif total >= 40:
            verdict = "🟡 Needs more detail"
        else:
            verdict = "🔴 Poor / vague report"

        rows.append({
            "Quality Score": total,
            "Quality Verdict": verdict,
            "Has Steps to Reproduce": "Yes" if signals_found["steps_to_reproduce"] else "No",
            "Has Expected/Actual Result": "Yes" if (signals_found["expected_result"] or signals_found["actual_result"]) else "No",
        })

    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# 3. Module-wise Severity Summary
# ----------------------------------------------------------------------
def module_severity_summary(df: pd.DataFrame, module_col: str, severity_col: str = "Predicted Severity"):
    """
    Returns a pivot table: rows = module, columns = severity, values = count.
    Also returns a 'risk score' per module (weighted count, Critical worth
    more than Major worth more than Minor) so the riskiest module stands out.
    """
    weights = {"Critical": 3, "Major": 2, "Minor": 1}

    pivot = (
        df.groupby([module_col, severity_col])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["Critical", "Major", "Minor"], fill_value=0)
    )

    pivot["Total Bugs"] = pivot.sum(axis=1)
    pivot["Risk Score"] = sum(
        pivot.get(sev, 0) * w for sev, w in weights.items()
    )
    pivot = pivot.sort_values("Risk Score", ascending=False)
    return pivot


# ----------------------------------------------------------------------
# 4. Priority / SLA Estimator
# ----------------------------------------------------------------------
SEVERITY_TO_SLA = {
    "Critical": {"priority": "P1 - Urgent", "sla": "Fix within 24 hours"},
    "Major": {"priority": "P2 - High", "sla": "Fix within 3 business days"},
    "Minor": {"priority": "P3 - Normal", "sla": "Fix within next sprint / 2 weeks"},
}


def estimate_priority(severity_series: pd.Series, quality_score_series: pd.Series = None):
    """
    Maps predicted severity to a suggested fix priority + SLA turnaround,
    the way a real QA/triage lead would bucket incoming tickets.

    If a quality score is supplied and it's very low, the report is also
    flagged as needing clarification before it can be actioned.
    """
    rows = []
    for i, sev in enumerate(severity_series):
        info = SEVERITY_TO_SLA.get(sev, {"priority": "P3 - Normal", "sla": "Fix within 2 weeks"})
        priority = info["priority"]
        sla = info["sla"]

        needs_clarification = False
        if quality_score_series is not None:
            q = quality_score_series.iloc[i]
            if q < 40:
                needs_clarification = True

        rows.append({
            "Suggested Priority": priority,
            "Suggested SLA": sla,
            "Needs Clarification First": "⚠️ Yes" if needs_clarification else "No",
        })

    return pd.DataFrame(rows)
