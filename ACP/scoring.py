import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from config import cfg
from scipy.special import expit
from scipy.optimize import minimize


def _finite_logits(logits):

    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 2 or logits.shape[1] != 2 or not np.isfinite(logits).all():
        raise ValueError("Classifier logits must be a finite [N,2] array")
    return logits


def logit_margins(logits):
    logits = _finite_logits(logits)
    margins = logits[:, 1] - logits[:, 0]
    if not np.isfinite(margins).all():
        raise ValueError("Classifier logit margins must be finite")
    return margins


def probs_from_logits(logits, temperature=1.0, slope=1.0, intercept=0.0):

    logits = _finite_logits(logits)
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    return expit(slope * logit_margins(logits) / temperature + intercept)


def fit_platt(labels, logits):
    """Fit sigmoid(a * logit_diff + b) on the validation set; test labels are never used."""
    margins = logit_margins(logits)
    labels = _labels(labels, len(margins)).astype(np.float64)

    def objective(parameters):
        values = parameters[0] * margins + parameters[1]
        return float(np.mean(np.logaddexp(0.0, values) - labels * values))

    result = minimize(objective, [1.0, 0.0], method="BFGS")
    if not result.success or not np.isfinite(result.x).all() or result.x[0] <= 0:
        raise RuntimeError(f"Platt calibration failed or reverses ranking: {result.message}")
    return float(result.x[0]), float(result.x[1])


def _labels(labels, count):
    labels = np.asarray(labels)
    if labels.shape != (count,) or count == 0 or not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must be a nonempty binary array matching the samples")
    if np.unique(labels).size != 2:
        raise ValueError("Development set must contain both classes")
    return labels.astype(np.int64)


def ranking_at_k(labels, scores, ks=(50, 100, 150, 300)):

    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Ranking scores must be a finite one-dimensional array")
    labels = _labels(labels, len(scores))
    order = np.argsort(-scores, kind="stable")
    rows = []
    for k in ks:
        if not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError("Top-K must be a positive integer")
        count = min(k, len(labels))
        positive_count = int(labels[order[:count]].sum())
        rows.append(
            {
                "k": int(k),
                "count": count,
                "positive_count": positive_count,
                "precision_at_k": positive_count / count,
                "recall_at_k": positive_count / int(labels.sum()),
            }
        )
    return rows


def pick_threshold(labels, probabilities):

    probabilities = np.asarray(probabilities, dtype=np.float64)
    if (
        probabilities.ndim != 1
        or not np.isfinite(probabilities).all()
        or ((probabilities < 0) | (probabilities > 1)).any()
    ):
        raise ValueError("Probabilities must be a finite one-dimensional array in [0,1]")
    labels = _labels(labels, len(probabilities))
    order = np.argsort(-probabilities, kind="stable")
    scores, ordered_labels = probabilities[order], labels[order]
    ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(scores) - 1]
    tp = np.cumsum(ordered_labels)[ends].astype(float)
    fp = ends + 1 - tp
    fn = labels.sum() - tp
    tn = len(labels) - labels.sum() - fp
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = np.divide(tp * tn - fp * fn, denominator, out=np.zeros_like(tp), where=denominator != 0)
    thresholds = scores[ends]
    if scores[0] < 1.0:
        thresholds = np.r_[thresholds, np.nextafter(scores[0], 1.0)]
        mcc = np.r_[mcc, 0.0]
    best = np.flatnonzero(np.isclose(mcc, mcc.max(), rtol=0, atol=1e-12))
    selected = best[np.argmin(np.abs(thresholds[best] - 0.5))]
    return float(thresholds[selected])


def classification_metrics(labels, probabilities, threshold, ranking_scores=None):
    predictions = probabilities >= threshold
    ranking_scores = probabilities if ranking_scores is None else ranking_scores
    return {
        "threshold": threshold,
        "auroc": roc_auc_score(labels, ranking_scores),
        "auprc": average_precision_score(labels, ranking_scores),
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "f1": f1_score(labels, predictions, zero_division=0),
        "mcc": matthews_corrcoef(labels, predictions),
        "brier": brier_score_loss(labels, probabilities),
    }


def print_metrics(name, metrics):
    values = " | ".join(
        f"{key}={metrics.get(key, float('nan')):.4f}"
        for key in (
            "accuracy",
            "precision",
            "recall",
            "f1",
            "mcc",
            "auroc",
            "auprc",
            "brier",
            "threshold",
        )
    )
    print(f"[CLASSIFIER] {name} | {values}", flush=True)


def save_evaluation(frame, logits, model, split, values=None):

    output = cfg.output_dir / cfg.classifier_output_name
    labels = frame.label.to_numpy()
    margins = model.platt_slope * logit_margins(logits) / model.temperature + model.platt_intercept
    probabilities = probs_from_logits(logits, model.temperature, model.platt_slope, model.platt_intercept)
    values = (
        classification_metrics(labels, probabilities, model.threshold, margins) if values is None else values
    )
    pd.DataFrame([{**values, "temperature": model.temperature, "platt_slope": model.platt_slope,
                   "platt_intercept": model.platt_intercept, "reward_scale": model.reward_scale}]).to_csv(
        output / f"{split}_metrics.csv", index=False
    )
    predictions = frame.copy()
    predictions["logit_0"], predictions["logit_1"] = logits[:, 0], logits[:, 1]
    predictions["prediction"] = (probabilities >= model.threshold).astype(int)
    if split == "dev":
        raw = logit_margins(logits)
        predictions["peptide_length"] = frame.sequence.str.len()
        predictions["raw_logit_margin"] = raw
        predictions["raw_positive_probability"] = probs_from_logits(logits)
        predictions["calibrated_positive_probability"] = probabilities
    else:
        predictions["logit_margin"] = margins
        predictions["probability"] = probabilities
    predictions.to_csv(output / f"{split}_predictions.csv", index=False)
    pd.DataFrame(ranking_at_k(labels, margins)).to_csv(output / f"{split}_ranking_metrics.csv", index=False)
    lengths = frame.sequence.str.len().to_numpy()
    subsets = [("all", np.ones(len(frame), dtype=bool))]
    if split == "dev":
        subsets += [
            ("short_6_10", (lengths >= 6) & (lengths <= 10)),
            ("short_7_10", (lengths >= 7) & (lengths <= 10)),
        ]
    subsets += [(f"length_{lo}_{hi}", (lengths >= lo) & (lengths <= hi)) for lo, hi in cfg.length_bins]
    rows = []
    for name, mask in subsets:
        part = labels[mask]
        positive = int(part.sum())
        reliable = np.unique(part).size == 2
        row = {
            "subset": name,
            "count": len(part),
            "positive_count": positive,
            "negative_count": len(part) - positive,
        }
        if split == "dev":
            row.update(
                ap=float(average_precision_score(part, raw[mask])) if reliable else np.nan,
                ap_reliable=reliable,
                ranking_score="raw_logit_margin",
            )
        elif reliable:
            row.update(classification_metrics(part, probabilities[mask], model.threshold, margins[mask]))
        rows.append(row)
    diagnostics = pd.DataFrame(rows)
    diagnostics.to_csv(output / f"{split}_subgroup_metrics.csv", index=False)
    print_metrics(split, values)
    if split == "test":
        short = diagnostics.loc[
            diagnostics.subset.eq(f"length_{cfg.min_length}_{cfg.classifier_short_length}")
        ].iloc[0]
        print_metrics("short test", short)
    return values