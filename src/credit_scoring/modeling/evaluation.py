"""Discrimination, probability calibration and explicit threshold costs."""
from pathlib import Path
import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             log_loss, precision_score, recall_score, roc_auc_score, roc_curve)


def evaluate(y, probabilities, threshold: float = .5) -> dict:
    y, p = np.asarray(y), np.asarray(probabilities, dtype=float)
    if y.shape != p.shape or y.ndim != 1 or len(np.unique(y)) != 2 or not np.isin(y, [0, 1]).all():
        raise ValueError('Evaluation requires aligned binary labels with both classes.')
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any() or not 0 <= threshold <= 1:
        raise ValueError('Probabilities and threshold must be in [0, 1].')
    predicted = p >= threshold
    fpr, tpr, _ = roc_curve(y, p)
    bins, ece = [], 0.
    assignment = np.minimum((p * 10).astype(int), 9)
    for bin_id in range(10):
        mask = assignment == bin_id
        if mask.any():
            mean, observed = float(p[mask].mean()), float(y[mask].mean())
            bins.append(dict(bin=bin_id, count=int(mask.sum()), mean_pd=mean, observed_rate=observed))
            ece += float(mask.mean()) * abs(mean - observed)
    return dict(roc_auc=float(roc_auc_score(y, p)), pr_auc=float(average_precision_score(y, p)),
                precision=float(precision_score(y, predicted, zero_division=0)),
                recall=float(recall_score(y, predicted, zero_division=0)),
                confusion_matrix=confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
                ks=float(np.max(tpr - fpr)), brier=float(brier_score_loss(y, p)),
                log_loss=float(log_loss(y, p, labels=[0, 1])), ece=ece, calibration_bins=bins,
                threshold=float(threshold), rows=len(y), default_rate=float(y.mean()))


def threshold_analysis(y, probabilities, *, false_negative_cost: float = 5.,
                       false_positive_cost: float = 1.) -> dict:
    if not np.isfinite([false_negative_cost, false_positive_cost]).all() or min(false_negative_cost, false_positive_cost) <= 0:
        raise ValueError('Business costs must be finite and positive.')
    evaluate(y, probabilities)  # Validate the shared boundary once.
    y, p = np.asarray(y), np.asarray(probabilities)
    # Sort once; derive all confusion counts without an O(n²) threshold loop.
    order = np.argsort(p)
    ordered_p, ordered_y = p[order], y[order]
    thresholds = np.unique(np.r_[0., p, 1.])
    positions = np.searchsorted(ordered_p, thresholds, side='left')
    cumulative_bad = np.r_[0, np.cumsum(ordered_y)]
    fn = cumulative_bad[positions]
    fp = len(y) - positions - (y.sum() - fn)
    costs = (fn * false_negative_cost + fp * false_positive_cost) / len(y)
    best = int(np.argmin(costs))
    # Keep a compact report; optimization uses every distinct validation PD.
    selected = np.unique(np.r_[np.linspace(0, len(thresholds) - 1, min(21, len(thresholds))).astype(int), best])
    return dict(selected_threshold=float(thresholds[best]), false_negative_cost=false_negative_cost,
                false_positive_cost=false_positive_cost,
                candidates=[dict(threshold=float(thresholds[i]), false_negatives=int(fn[i]),
                                 false_positives=int(fp[i]), mean_cost=float(costs[i])) for i in selected])


def save_evaluation_plot(y, probabilities, path: str | Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay
    metrics = evaluate(y, probabilities)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    RocCurveDisplay.from_predictions(y, probabilities, ax=axes[0])
    PrecisionRecallDisplay.from_predictions(y, probabilities, ax=axes[1])
    bins = metrics['calibration_bins']
    axes[2].plot([b['mean_pd'] for b in bins], [b['observed_rate'] for b in bins], 'o-')
    axes[2].plot([0, 1], [0, 1], '--', color='gray')
    axes[2].set(xlabel='Mean predicted PD', ylabel='Observed event rate', title='Held-out calibration')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
