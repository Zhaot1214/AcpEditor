from __future__ import annotations

import argparse
import json
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from sklearn.metrics import average_precision_score, recall_score

from ACP.model import ACPClassifier
from ACP.scoring import (
    fit_platt,
    logit_margins,
    probs_from_logits,
    pick_threshold,
    classification_metrics,
    save_evaluation,
)
from config import cfg, seed_everything


def logits_from_features(model: ACPClassifier, features: list[torch.Tensor]) -> torch.Tensor:
    embeddings = pad_sequence(features, batch_first=True).to(cfg.device).float()
    lengths = torch.tensor([len(row) for row in features], device=cfg.device)
    mask = torch.arange(embeddings.shape[1], device=cfg.device)[None, :] < lengths[:, None]
    return model.head(embeddings, mask)


@torch.inference_mode()
def predict_from_features(model: ACPClassifier, features: list[torch.Tensor]) -> np.ndarray:

    model.head.eval()
    if not features:
        return np.empty((0, 2), dtype=np.float32)
    return np.concatenate(
        [
            logits_from_features(model, features[start : start + cfg.classifier_batch_size])
            .float()
            .cpu()
            .numpy()
            for start in range(0, len(features), cfg.classifier_batch_size)
        ]
    )


def training_pos_weight(labels):

    labels = np.asarray(labels)
    if not np.isin(labels, [0, 1]).all() or np.unique(labels).size != 2:
        raise ValueError("Classifier Train must contain both binary classes")
    return float((labels == 0).sum() / (labels == 1).sum())


def weighted_dev_loss(labels, logits, positive_weight):

    return float(
        F.cross_entropy(
            torch.as_tensor(logits, dtype=torch.float32),
            torch.as_tensor(labels, dtype=torch.long),
            weight=torch.tensor([1.0, positive_weight]),
        )
    )


def _subset_auprc(labels: np.ndarray, margins: np.ndarray, mask: np.ndarray) -> float:

    subset = labels[mask]
    return (
        float(average_precision_score(subset, margins[mask])) if np.unique(subset).size == 2 else float("nan")
    )


def _cosine_schedule(optimizer, total_steps: int):
    warmup_steps = max(1, int(total_steps * cfg.classifier_warmup_fraction))

    def scale(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + np.cos(np.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def dev_metrics(frame, logits, positive_weight, slope=1.0, intercept=0.0):
    labels = frame.label.to_numpy()
    lengths = frame.sequence.str.len().to_numpy()
    probabilities = probs_from_logits(logits, slope=slope, intercept=intercept)
    margins = slope * logit_margins(logits) + intercept
    threshold = pick_threshold(labels, probabilities)
    values = classification_metrics(labels, probabilities, threshold, margins)
    values["dev_loss"] = weighted_dev_loss(labels, logits, positive_weight)
    short = (lengths >= cfg.min_length) & (lengths <= cfg.classifier_short_length)
    short7 = (lengths >= 7) & (lengths <= cfg.classifier_short_length)
    values["short_auprc"] = _subset_auprc(labels, margins, short)
    values["short_7_10_auprc"] = _subset_auprc(labels, margins, short7)
    values["short_recall"] = (
        recall_score(labels[short], probabilities[short] >= threshold, zero_division=0)
        if np.unique(labels[short]).size == 2
        else float("nan")
    )

    for low, high in cfg.length_bins:
        values[f"ap_{low}_{high}"] = _subset_auprc(labels, margins, (lengths >= low) & (lengths <= high))
    return threshold, values


def train():

    output_dir = cfg.output_dir / cfg.classifier_output_name
    checkpoint = cfg.model_dir / cfg.classifier_ckpt
    cfg.model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(cfg.seed)
    data_dir = cfg.data_dir / "processed"
    train_frame = pd.read_csv(data_dir / "classifier_train.csv")
    dev_frame = pd.read_csv(data_dir / "classifier_dev.csv")
    train_labels = torch.tensor(train_frame.label.to_numpy(), dtype=torch.long)
    positive_weight = training_pos_weight(train_frame.label.to_numpy())
    training = {
        "class_weighting": "train_negative_positive_ratio",
        "positive_weight": positive_weight,
        "positive_count": int(train_frame.label.eq(1).sum()),
        "negative_count": int(train_frame.label.eq(0).sum()),
    }
    model = ACPClassifier()
    if cfg.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    total_started = perf_counter()
    print(
        f"[CLASSIFIER] train={len(train_frame)} | dev={len(dev_frame)} "
        f"| encoder={model.encoder_name} | pooling=mean+max+cnn3/5 | hidden=128 dropout=0.5",
        flush=True,
    )

    class_weights = torch.tensor([1.0, positive_weight], dtype=torch.float32, device=cfg.device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    print(
        f"[CLASSIFIER] pos_weight={positive_weight:.6f} "
        f"| positive={training['positive_count']} negative={training['negative_count']}",
        flush=True,
    )
    parameters = list(model.head.parameters())
    optimizer = torch.optim.AdamW(
        parameters,
        lr=cfg.classifier_learning_rate,
        weight_decay=cfg.classifier_weight_decay,
    )
    steps_per_epoch = int(np.ceil(len(train_frame) / cfg.classifier_batch_size))
    scheduler = _cosine_schedule(optimizer, cfg.classifier_epochs * steps_per_epoch)
    print(
        f"[CLASSIFIER] trainable={sum(parameter.numel() for parameter in parameters)} "
        f"| feature_dim={model.head.config['feature_dim']} "
        f"| batch={cfg.classifier_batch_size}",
        flush=True,
    )

    started = perf_counter()

    train_features = model.residue_features(train_frame.sequence.tolist())
    dev_features = model.residue_features(dev_frame.sequence.tolist())
    print(
        f"[CLASSIFIER] frozen residue features | train={len(train_features)} "
        f"| dev={len(dev_features)} | time={perf_counter() - started:.1f}s",
        flush=True,
    )

    dev_labels = dev_frame.label.to_numpy()
    if np.unique(dev_labels).size != 2:
        raise ValueError("Development set must contain both classes")
    best_ap, stale, history = -float("inf"), 0, []
    stop_reason = "max_epochs_reached"

    for epoch in range(cfg.classifier_epochs):
        started = perf_counter()
        model.head.train()
        order = torch.randperm(len(train_frame))
        loss_sum = weight_sum = 0.0
        for start in range(0, len(order), cfg.classifier_batch_size):
            indices = order[start : start + cfg.classifier_batch_size].tolist()
            labels = train_labels[indices].to(cfg.device)
            logits = logits_from_features(model, [train_features[index] for index in indices])
            loss = criterion(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            scheduler.step()
            weight = float(class_weights[labels].sum())
            loss_sum += loss.item() * weight
            weight_sum += weight

        dev_logits = predict_from_features(model, dev_features)
        threshold, values = dev_metrics(dev_frame, dev_logits, positive_weight)
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": loss_sum / weight_sum,
                "head_lr": float(optimizer.param_groups[0]["lr"]),
                **values,
            }
        )
        pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
        print(
            f"[CLASSIFIER] {epoch + 1:02d}/{cfg.classifier_epochs} "
            f"| loss={history[-1]['train_loss']:.4f} | dev_AP={values['auprc']:.4f} "
            f"| short_AP={values['short_auprc']:.4f} | time={perf_counter() - started:.1f}s",
            flush=True,
        )
        if values["auprc"] > best_ap:
            best_ap, stale = values["auprc"], 0
            state = model.checkpoint(threshold, temperature=1.0, reward_scale=1.0)
            state["training"] = training
            state["selection"] = {
                "metric": "dev_auprc",
                "epoch": epoch + 1,
                "dev_auprc": float(values["auprc"]),
                "dev_short_auprc": float(values["short_auprc"]),
                "dev_short_7_10_auprc": float(values["short_7_10_auprc"]),
            }
            torch.save(state, checkpoint)
        else:
            stale += 1
            if stale >= cfg.classifier_patience:
                print(f"[CLASSIFIER] early stop | best_dev_AP={best_ap:.4f}", flush=True)
                stop_reason = f"early_stop_after_{stale}_non_improving_epochs"
                break

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_weights(state)
    dev_logits = predict_from_features(model, dev_features)
    slope, intercept = fit_platt(dev_labels, dev_logits)
    calibrated_margins = slope * logit_margins(dev_logits) + intercept
    reward_scale = max(
        float(np.quantile(calibrated_margins, 0.75) - np.quantile(calibrated_margins, 0.25)),
        cfg.classifier_reward_scale_floor,
    )

    threshold, final_metrics = dev_metrics(
        dev_frame, dev_logits, positive_weight, slope, intercept
    )
    model.calibration_temperature = 1.0
    model.temperature = 1.0
    model.platt_slope, model.platt_intercept = slope, intercept
    model.threshold = threshold
    model.reward_scale = reward_scale
    save_evaluation(dev_frame, dev_logits, model, "dev_calibrated", final_metrics)
    calibrated_state = model.checkpoint(threshold, 1.0, reward_scale)
    calibrated_state["selection"] = state["selection"]
    calibrated_state["training"] = training
    calibrated_state["calibration"] = {
        "split": "dev",
        "metric": "binary_nll",
        "method": "platt",
        "slope": slope,
        "intercept": intercept,
        "reward_scale_metric": "calibrated_logit_iqr_diagnostic_only",
        "reward_scale": reward_scale,
        "probability_mode": "platt_scaled",
    }
    torch.save(calibrated_state, checkpoint)

    final_metrics.pop("short_recall")
    save_evaluation(dev_frame, dev_logits, model, "dev", final_metrics)
    peak_memory = int(torch.cuda.max_memory_allocated()) if cfg.device.startswith("cuda") else 0
    print(f"[CLASSIFIER] Platt slope={slope:.4f} | intercept={intercept:.4f} | reward_scale={reward_scale:.4f}", flush=True)
    print(
        f"[CLASSIFIER] dev | AP={final_metrics['auprc']:.4f} "
        f"| short_6_10_AP={final_metrics['short_auprc']:.4f} "
        f"| short_7_10_AP={final_metrics['short_7_10_auprc']:.4f}",
        flush=True,
    )
    evaluate_final(model)
    (output_dir / "training_summary.json").write_text(
        json.dumps(
            {
                "stop_reason": stop_reason,
                "best_epoch": int(calibrated_state["selection"]["epoch"]),
                "best_dev_auprc": float(calibrated_state["selection"]["dev_auprc"]),
                "selection_metric": "auprc",
                **training,
                "elapsed_seconds": perf_counter() - total_started,
                "peak_cuda_memory_bytes": peak_memory,
                "test_evaluated": True,
                "formal_roots_evaluated": (cfg.data_dir / "processed/formal_roots_selection.json").exists(),
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def evaluate_final(model=None):

    from ACP.data import score_formal_roots

    model = ACPClassifier.load() if model is None else model
    frame = pd.read_csv(cfg.data_dir / "processed" / "classifier_test.csv")
    logits = predict_from_features(model, model.residue_features(frame.sequence.tolist()))
    save_evaluation(frame, logits, model, "test")
    if cfg.classifier_update_formal_roots:
        if (cfg.data_dir / "processed/formal_roots_selection.json").exists():
            score_formal_roots(model)
        else:
            print("[CLASSIFIER] archived formal roots are missing; see Data and checkpoints in README.md", flush=True)
    else:
        output_dir = cfg.output_dir / cfg.classifier_output_name
        for group in ("positive", "negative", "random"):
            roots = pd.read_csv(cfg.data_dir / "processed" / f"formal_{group}_roots.csv")
            roots["initial_probability"] = model.predict(roots.sequence.tolist())
            roots.to_csv(output_dir / f"formal_{group}_root_scores.csv", index=False)
            print(f"[CLASSIFIER] {group} | fixed roots={len(roots)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train or explicitly final-evaluate the classifier")
    parser.add_argument(
        "--final-evaluate",
        action="store_true",
        help="Run test and formal-root scoring for an already frozen checkpoint",
    )
    arguments = parser.parse_args()
    if arguments.final_evaluate:
        evaluate_final()
    else:
        train()
