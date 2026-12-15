"""Metrics for a clinical federated setting.

Global accuracy is the least informative number here.  Medical datasets are
heavily imbalanced -- in DermaMNIST one class holds two thirds of the data --
so a model can score well overall while failing on the conditions that matter.
The metrics below therefore lead with per-class quantities: macro F1, balanced
accuracy, and the sensitivity/specificity pair that a clinical reader expects.

Fairness across hospitals is reported as well.  A federation is not working if
the average hospital does well while the smallest one does not, and that
distinction is invisible in a pooled test metric.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y_true.astype(int), y_pred.astype(int)), 1)
    return cm


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                           n_classes: int) -> Dict[str, float]:
    cm = confusion_matrix(y_true, y_pred, n_classes)
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1).astype(float)
    predicted = cm.sum(axis=0).astype(float)
    total = cm.sum()

    prec = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    rec = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    denom = prec + rec
    f1 = np.divide(2 * prec * rec, denom, out=np.zeros_like(tp), where=denom > 0)

    present = support > 0          # never average over classes absent from the split
    w = support / max(total, 1)

    out = {
        "accuracy": float(tp.sum() / max(total, 1)),
        "precision_macro": float(prec[present].mean()) if present.any() else 0.0,
        "recall_macro": float(rec[present].mean()) if present.any() else 0.0,
        "f1_macro": float(f1[present].mean()) if present.any() else 0.0,
        "f1_weighted": float((f1 * w).sum()),
        # Balanced accuracy is mean per-class recall: the headline number that
        # does not let a dominant class hide a failure on a rare one.
        "balanced_accuracy": float(rec[present].mean()) if present.any() else 0.0,
    }

    # Sensitivity and specificity are reported per class in the one-vs-rest
    # sense and then macro-averaged; for a binary task this reduces to the
    # familiar clinical pair.
    sens, spec = [], []
    for c in range(n_classes):
        if support[c] == 0:
            continue
        tp_c = cm[c, c]
        fn_c = cm[c].sum() - tp_c
        fp_c = cm[:, c].sum() - tp_c
        tn_c = total - tp_c - fn_c - fp_c
        sens.append(tp_c / max(tp_c + fn_c, 1))
        spec.append(tn_c / max(tn_c + fp_c, 1))
    out["sensitivity_macro"] = float(np.mean(sens)) if sens else 0.0
    out["specificity_macro"] = float(np.mean(spec)) if spec else 0.0
    out["worst_class_recall"] = float(rec[present].min()) if present.any() else 0.0
    return out


def roc_auc(y_true: np.ndarray, scores: np.ndarray, n_classes: int) -> Optional[float]:
    """One-vs-rest macro AUC, computed by rank without scikit-learn.

    Returns None when no class admits both positives and negatives, which can
    happen on a small evaluation split.
    """
    aucs = []
    for c in range(n_classes):
        pos = y_true == c
        n_pos, n_neg = int(pos.sum()), int((~pos).sum())
        if n_pos == 0 or n_neg == 0:
            continue
        s = scores[:, c]
        order = np.argsort(s, kind="mergesort")
        ranks = np.empty(len(s), dtype=float)
        ranks[order] = np.arange(1, len(s) + 1)
        # Average ranks within ties, or tied scores bias the statistic.
        _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
        sums = np.zeros(len(counts))
        np.add.at(sums, inv, ranks)
        ranks = (sums / counts)[inv]
        auc = (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
        aucs.append(float(auc))
    return float(np.mean(aucs)) if aucs else None


def attack_success_rate(y_true: np.ndarray, y_pred: np.ndarray,
                        source_class: int, target_class: int) -> float:
    """Fraction of source-class samples predicted as the target class."""
    mask = y_true == source_class
    if not mask.any():
        return 0.0
    return float((y_pred[mask] == target_class).mean())


def backdoor_success_rate(y_pred_triggered: np.ndarray, target_class: int) -> float:
    """Fraction of triggered non-target samples predicted as the target."""
    if len(y_pred_triggered) == 0:
        return 0.0
    return float((y_pred_triggered == target_class).mean())


def detection_metrics(flagged: Sequence[int], malicious: Sequence[int],
                      participants: Sequence[int]) -> Dict[str, float]:
    """Detection quality over the hospitals that actually took part this round."""
    part = set(participants)
    mal = set(malicious) & part
    hon = part - mal
    fl = set(flagged) & part
    tp = len(fl & mal)
    fp = len(fl & hon)
    fn = len(mal - fl)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(len(mal), 1) if mal else None
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "detection_rate": float(rec) if rec is not None else None,
        "false_positive_rate": float(fp / max(len(hon), 1)) if hon else 0.0,
        "detection_precision": float(prec),
        "detection_f1": float(2 * prec * rec / (prec + rec)) if rec else None,
    }


def fairness_metrics(per_hospital_accuracy: Dict[int, float]) -> Dict[str, float]:
    """How evenly the global model serves the participating hospitals.

    A federation that raises the mean while abandoning its worst-served site has
    not succeeded, so the minimum and the spread are reported alongside the mean.
    """
    if not per_hospital_accuracy:
        return {}
    v = np.array(list(per_hospital_accuracy.values()), dtype=float)
    return {
        "hospital_acc_mean": float(v.mean()),
        "hospital_acc_min": float(v.min()),
        "hospital_acc_max": float(v.max()),
        "hospital_acc_std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
        "hospital_acc_gap": float(v.max() - v.min()),
    }
