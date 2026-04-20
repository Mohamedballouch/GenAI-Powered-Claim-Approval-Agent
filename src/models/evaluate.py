"""Model evaluation utilities."""

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_model(
    model, X_test, y_test, threshold: float = 0.5
) -> dict[str, Any]:
    """Evaluate a trained model and return a structured metrics dictionary."""

    probas = model.predict_proba(X_test)[:, 1]
    preds = (probas >= threshold).astype(int)

    metrics: dict[str, Any] = {
        "threshold": threshold,
        "roc_auc": round(float(roc_auc_score(y_test, probas)), 4),
        "pr_auc": round(float(average_precision_score(y_test, probas)), 4),
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "declined_class": {
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
        },
        "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
    }

    # Print a human-readable summary
    print(f"\n  ROC-AUC:  {metrics['roc_auc']}")
    print(f"  PR-AUC:   {metrics['pr_auc']}")
    print(f"  Accuracy: {metrics['accuracy']}")
    d = metrics["declined_class"]
    print(f"  Declined — P: {d['precision']}  R: {d['recall']}  F1: {d['f1']}")
    cm = metrics["confusion_matrix"]
    print(f"  Confusion matrix (rows=actual, cols=predicted):")
    print(f"    Completed: {cm[0]}")
    print(f"    Declined:  {cm[1]}")

    return metrics
