"""Evaluation module.

Reproduces the independent test-set evaluation of 03_model_evaluation.ipynb:
metric computation, confusion matrix, ROC curve data and the classification
report. Shared by the command-line entry point and the Streamlit application.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from config import SCORING_METRICS


def compute_metrics(y_true, y_pred, y_prob) -> dict:
    """Compute the five evaluation metrics used across the project."""
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred)),
        "Recall": float(recall_score(y_true, y_pred)),
        "F1-score": float(f1_score(y_true, y_pred)),
        "ROC-AUC": float(roc_auc_score(y_true, y_prob)),
    }


def confusion_data(y_true, y_pred) -> dict:
    """Return the confusion matrix plus labelled cell counts."""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "matrix": cm,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def roc_data(y_true, y_prob) -> dict:
    """Return ROC curve coordinates and the AUC score."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return {"fpr": fpr, "tpr": tpr, "auc": float(roc_auc_score(y_true, y_prob))}


def report_text(y_true, y_pred) -> str:
    """Formatted classification report for the two outcome classes."""
    return classification_report(
        y_true, y_pred, target_names=["Did not survive", "Survived"], digits=4
    )


def threshold_table(y_true, y_prob, thresholds=(0.3, 0.4, 0.5, 0.6, 0.7)) -> pd.DataFrame:
    """Metric sensitivity across candidate decision thresholds."""
    rows = []
    for threshold in thresholds:
        predicted = (np.asarray(y_prob) >= threshold).astype(int)
        rows.append({
            "Threshold": threshold,
            "Accuracy": accuracy_score(y_true, predicted),
            "Precision": precision_score(y_true, predicted),
            "Recall": recall_score(y_true, predicted),
            "F1-score": f1_score(y_true, predicted),
        })
    return pd.DataFrame(rows)


def evaluate_on_test(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Full evaluation bundle for the held-out test set."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "metrics": compute_metrics(y_test, y_pred, y_prob),
        "confusion": confusion_data(y_test, y_pred),
        "roc": roc_data(y_test, y_prob),
        "report": report_text(y_test, y_pred),
        "thresholds": threshold_table(y_test, y_prob),
        "n_samples": int(len(y_test)),
    }
