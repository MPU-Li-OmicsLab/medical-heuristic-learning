from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    micro_f1 = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    classes = np.unique(y_true)
    is_binary = classes.size <= 2
    f1 = macro_f1

    sensitivity = float("nan")
    specificity = float("nan")
    tp = 0
    fp = 0
    tn = 0
    fn = 0
    if is_binary:
        f1 = float(f1_score(y_true, y_pred, average="binary", zero_division=0))
        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        tn = int(((y_true == 0) & (y_pred == 0)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())
        sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    return {
        "ACC": acc,
        "F1": f1,
        "Macro-F1": macro_f1,
        "Micro-F1": micro_f1,
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
    }


def generate_metric_description(metric_priority: list[str] | tuple[str, ...]) -> str:
    metrics = [m.strip() for m in metric_priority if m and m.strip()]
    if not metrics:
        return "This optimization focuses on overall predictive performance."
    if len(metrics) == 1:
        description = f"Final model selection favors the version with the highest validation score for {metrics[0]}."
    else:
        description = (
            "Where possible, look for changes that improve several metrics together. "
            "Consider how each change affects the other configured metrics. "
            "When a trade-off is necessary, favor the higher-priority metric and briefly explain the trade-off.\n\n"
            f"Final model selection compares validation scores in this order ({', '.join(metrics)}). "
            "If two versions tie on a metric, compare the next one. "
            "The version with the higher score on the first metric that differs ranks higher."
        )
    if "Macro-F1" in metrics:
        description += " Macro-F1 is the unweighted mean of per-class F1 scores."
    if "Micro-F1" in metrics:
        description += (
            " Micro-F1 pools true positives, false positives, and false negatives across classes before computing F1."
        )
    return description
