"""Calculate machine-readable metrics on held-out labeled data."""

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from mlguard.data.ingestion import TARGET_LABELS


def evaluate_model(
    model: Pipeline,
    features: pd.DataFrame,
    target: pd.Series,
    *,
    positive_label: int,
) -> dict[str, object]:
    """Evaluate predictions and use the configured class probability for ROC-AUC."""
    labels = list(TARGET_LABELS)
    predictions = model.predict(features)
    positive_index = list(model.classes_).index(positive_label)
    probabilities = model.predict_proba(features)[:, positive_index]
    return {
        "positive_label": positive_label,
        "positive_class": TARGET_LABELS[positive_label],
        "label_order": labels,
        "test_rows": len(target),
        "accuracy": float(accuracy_score(target, predictions)),
        "precision": float(
            precision_score(
                target, predictions, pos_label=positive_label, zero_division=0
            )
        ),
        "recall": float(
            recall_score(target, predictions, pos_label=positive_label, zero_division=0)
        ),
        "f1": float(
            f1_score(target, predictions, pos_label=positive_label, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(target.eq(positive_label), probabilities)),
        "confusion_matrix": confusion_matrix(
            target, predictions, labels=labels
        ).tolist(),
        "classification_report": classification_report(
            target,
            predictions,
            labels=labels,
            target_names=list(TARGET_LABELS.values()),
            output_dict=True,
            zero_division=0,
        ),
    }
