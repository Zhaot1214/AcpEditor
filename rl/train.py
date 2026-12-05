from collections import defaultdict
from dataclasses import asdict
import json
from math import isfinite
import random
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ACP.data import random_position_roots
from ACP.reward import Reward
from config import cfg, seed_everything
from rl.env import Operation, Rollout, rollout
from rl.policy import Editor


class StepBaseline:
    """Keep one historical return baseline for each decision step."""

    def __init__(self, decay):
        self.decay = decay
        self.means = [0.0] * cfg.max_steps
        self.initialized = [False] * cfg.max_steps

    def update(self, records):
        values = defaultdict(list)
        for row in records:
            values[row["step"] - 1].append(row["reward_to_go"])
        for step, returns in values.items():
            mean = sum(returns) / len(returns)
            self.means[step] = (
                self.decay * self.means[step] + (1 - self.decay) * mean if self.initialized[step] else mean
            )
            self.initialized[step] = True


def collect(model, roots, position_only):

    sequences, records, repeats = [], [], []
    for start in range(0, len(roots), cfg.batch_size):
        batch = rollout(model, roots[start : start + cfg.batch_size], position_only)
        for row in batch.records:
            row["root_index"] += start
        sequences.extend(batch.sequences)
        records.extend(batch.records)
        repeats.extend(batch.repeat_counts)
    return Rollout(sequences, records, repeats)


def best_visited_sequences(reward, roots, trajectory):
    """Return the highest-fast visited state per trajectory (including the root)."""

    records = trajectory.records
    n, steps = len(roots), len(records)
    parents = [row["parent_sequence"] for row in records]
    children = [row["sequence"] for row in records]
    state_roots = [roots[row["root_index"]] for row in records]
    fast = reward.fast(roots + parents + children, roots + state_roots + state_roots)
    best = list(roots)
    best_fast = [float(value) for value in fast[:n]]
    for row, child, value in zip(records, children, fast[n + steps :]):
        index = row["root_index"]
        value = float(value)
        if value > best_fast[index]:
            best_fast[index] = value
            best[index] = child
    return best


def score_trajectories(reward, roots, trajectory, baseline):
    """Assign reward-to-go from the best fast state visited on each trajectory.

    Steps before the peak get a positive reward equal to the remaining gain to the
    peak; with degradation_penalty enabled, steps after the peak get a negative score
    proportional to the drop, floored at degradation_floor.

    advantage equals reward_to_go directly (no EMA subtraction); the baseline is only
    kept for logging.
    """

    records = trajectory.records
    n, steps = len(roots), len(records)
    parents = [row["parent_sequence"] for row in records]
    children = [row["sequence"] for row in records]
    state_roots = [roots[row["root_index"]] for row in records]
    fast = reward.fast(roots + parents + children, roots + state_roots + state_roots)
    root_fast, after = fast[:n], fast[n + steps :]

    states = [[root] for root in roots]
    values = [[float(value)] for value in root_fast]
    rows = [[] for _ in range(n)]
    for row, child, value in zip(records, children, after):
        index = row["root_index"]
        states[index].append(child)
        values[index].append(float(value))
        rows[index].append(row)

    offsets = [
        max(range(len(values[index])), key=lambda position: values[index][position])
        for index in range(n)
    ]
    components = reward.reward_terms(roots, [states[index][offsets[index]] for index in range(n)])
    returns = [
        sum(
            row[key]
            for key in ("activity_gain", "charge_return", "hydrophobicity_return", "structure_return")
        )
        for row in components
    ]
    for index, value in enumerate(returns):
        if value < 0:
            offsets[index] = 0
            returns[index] = 0.0
            components[index] = {
                "activity_gain": 0.0,
                "activity_probability_gain": 0.0,
                "activity_logit_gain": 0.0,
                "charge_return": 0.0,
                "hydrophobicity_return": 0.0,
                "structure_return": 0.0,
            }

    last = {}
    for index in range(n):
        origin = values[index][0]
        peak = values[index][offsets[index]]
        running = origin
        for step, (row, value) in enumerate(zip(rows[index], values[index][1:]), 1):
            previous = running
            running = max(running, value)
            if step <= offsets[index]:
                future = returns[index] - (previous - origin)
            elif cfg.degradation_penalty:
                future = max(
                    min(0.0, cfg.degradation_penalty * (value - peak) + cfg.degradation_tolerance),
                    cfg.degradation_floor,
                )
            else:
                future = 0.0
            step_fast_return = value - values[index][step - 1]
            row.update(
                step_fast_return=step_fast_return,
                step_reward=step_fast_return,
                reward_to_go=future,
                baseline=baseline.means[step - 1],
                advantage=future,
                terminal=False,
                terminal_structure_return=0.0,
                best_step=offsets[index],
            )
            last[index] = row
    for index, row in last.items():
        row["terminal"] = True
        row["terminal_structure_return"] = components[index]["structure_return"]
        row["step_reward"] += row["terminal_structure_return"]
    return returns, components


def score_terminal_trajectories(reward, roots, trajectory):
    """Score actual terminal states and center returns with a per-root RLOO baseline."""

    if len(roots) != len(trajectory.sequences):
        raise ValueError("terminal returns require one root per trajectory")
    if len(roots) < 2:
        raise ValueError("terminal RLOO requires at least two trajectories per batch")

    components = reward.reward_terms(roots, trajectory.sequences)
    returns = [
        sum(
            row[key]
            for key in ("activity_gain", "charge_return", "hydrophobicity_return", "structure_return")
        )
        for row in components
    ]
    total = sum(returns)
    advantages = [value - (total - value) / (len(returns) - 1) for value in returns]

    last = {}
    for row in trajectory.records:
        index = row["root_index"]
        row.update(
            step_fast_return=float("nan"),
            step_reward=float("nan"),
            reward_to_go=returns[index],
            baseline=returns[index] - advantages[index],
            advantage=advantages[index],
            advantage_method="terminal_rloo",
            terminal=False,
            terminal_structure_return=0.0,
            terminal_step=0,
        )
        last[index] = row
    if len(last) != len(roots):
        raise RuntimeError("terminal trajectory is missing a decision record")
    for index, row in last.items():
        row["terminal"] = True
        row["terminal_step"] = row["step"]
        row["terminal_structure_return"] = components[index]["structure_return"]
    return returns, components


def reinforce_update(model, trajectory, optimizer, baseline, position_only):
    """Update the policy before adding this batch to the historical baseline."""
    records = trajectory.records
    n = len(trajectory.sequences)
    metrics = defaultdict(float)
    parameters = [p for group in optimizer.param_groups for p in group["params"]]
    ordered = sorted(records, key=lambda row: len(row["parent_sequence"]))
    started = perf_counter()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for start in range(0, len(ordered), cfg.batch_size):
        batch = ordered[start : start + cfg.batch_size]
        log_probs, entropies = model.action_log_probs(batch, position_only)
        scale = log_probs.new_tensor([0.5 if row.get("repeated") else 1.0 for row in batch])
        advantage = log_probs.new_tensor([row["advantage"] for row in batch])
        policy_loss = -((log_probs * scale) * advantage).sum() / n
        if not torch.isfinite(policy_loss):
            raise FloatingPointError("non-finite value in the REINFORCE loss")
        policy_loss.backward()
        metrics["policy_loss"] += policy_loss.item()
        metrics["operation_entropy"] += entropies.detach().sum().item() / len(records)
    norm = torch.nn.utils.clip_grad_norm_(parameters, cfg.max_grad_norm, error_if_nonfinite=True)
    optimizer.step()
    baseline.update(records)
    optimizer.zero_grad(set_to_none=True)
    metrics.update(
        loss=metrics["policy_loss"],
        grad_norm=norm.item(),
        reinforce_seconds=perf_counter() - started,
        adam_updates=1,
    )
    return dict(metrics)


def trajectory_metrics(trajectory, returns, components):
    records = trajectory.records
    counts = {op.name: sum(row["operation"] == op.name for row in records) for op in Operation}
    metrics = {
        "return": float(np.mean(returns)),
        "activity_gain": float(np.mean([r["activity_gain"] for r in components])),
        "steps": len(records) / len(returns),
        "edits": sum(row["operation"] != "STOP" for row in records) / len(returns),
        "repeat_count": sum(trajectory.repeat_counts),
        "trajectory_count": len(returns),
        "decision_count": len(records),
    }
    for name in ("charge_return", "hydrophobicity_return", "structure_return"):
        metrics[name] = float(np.mean([row[name] for row in components]))
    for op in Operation:
        metrics[f"operation_{op.name.lower()}_count"] = counts[op.name]
        metrics[f"operation_{op.name.lower()}_fraction"] = counts[op.name] / len(records)
    for step in range(1, cfg.max_steps + 1):
        rows = [row for row in records if row["step"] == step]
        metrics[f"stop_rate_step_{step}"] = (
            sum(row["operation"] == "STOP" for row in rows) / len(rows) if rows else 0.0
        )
    initial = [row for row in records if row["step"] == 1]
    for op in Operation:
        key = f"{op.name.lower()}_probability"
        metrics[f"initial_{key}"] = sum(row[key] for row in initial) / len(initial)
    return metrics


def print_training_metrics(label, metrics):
    operations = " ".join(
        f"{op.name}={metrics[f'operation_{op.name.lower()}_fraction']:.1%}" for op in Operation
    )
    stop_rates = ",".join(f"{metrics[f'stop_rate_step_{step}']:.1%}" for step in range(1, cfg.max_steps + 1))
    print(
        f"{label} | return={metrics['return']:+.4f} | activity_gain={metrics['activity_gain']:+.4f} "
        f"| loss={metrics['loss']:.4f} | PG={metrics['policy_loss']:.4f} "
        f"| entropy={metrics['operation_entropy']:.3f} | {operations} | decisions={metrics['steps']:.2f} "
        f"| edits={metrics['edits']:.2f} | stop_by_step={stop_rates} | grad_norm={metrics['grad_norm']:.3f} "
        f"| cache_hits ESMC={metrics['esmc_policy_cache_hits']} DAPT={metrics['dapt_cache_hits']} "
        f"fold_disk={metrics['fold_disk_cache_hits']} "
        f"| time={metrics['seconds']:.1f}s",
        flush=True,
    )


def model_costs(model):
    return {
        "esmc_policy_seconds": model.encoder_seconds,
        "esmc_policy_sequences": model.encoder_sequences,
        "esmc_policy_calls": model.encoder_calls,
        "esmc_policy_cache_hits": model.encoder_requests - model.encoder_sequences,
        "dapt_seconds": model.decoder_seconds,
        "dapt_sequences": model.decoder_sequences,
        "dapt_calls": model.decoder_calls,
        "dapt_cache_hits": model.encoder.amino_requests - model.encoder.amino_sequences,
    }


@torch.no_grad()
def evaluate_positions(model, reward, roots):

    started = perf_counter()
    numpy_state, python_state = np.random.get_state(), random.getstate()
    training = model.training
    before = {**model_costs(model), **reward.costs()}
    try:
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
            seed_everything(cfg.seed + 1_000_003)
            model.eval()
            repeated = [root for root in roots for _ in range(cfg.rl_dev_trajectories)]
            trajectory = collect(model, repeated, True)
            components = reward.reward_terms(repeated, best_visited_sequences(reward, repeated, trajectory))
            values = {
                name: np.array([row[name] for row in components]).reshape(len(roots), -1).mean(1)
                for name in ("activity_gain", "charge_return", "hydrophobicity_return", "structure_return")
            }
            root_returns = sum(values.values())
            dev_return = float(root_returns.mean())
            if not isfinite(dev_return):
                raise FloatingPointError("non-finite dev return in stage 1; cannot select a checkpoint")
            metrics = {
                "dev_return": dev_return,
                "dev_root_count": len(roots),
                "dev_trajectory_count": len(repeated),
                "dev_return_se": (
                    float(root_returns.std(ddof=1) / np.sqrt(len(roots))) if len(roots) > 1 else float("nan")
                ),
                **{f"dev_{name}": float(value.mean()) for name, value in values.items()},
            }
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)
        model.train(training)
    after = {**model_costs(model), **reward.costs()}
    metrics.update({f"dev_{key}": after[key] - value for key, value in before.items()})
    metrics["dev_seconds"] = perf_counter() - started
    return metrics


def train():
    if (
        min(cfg.train_epochs, cfg.rl_eval_interval, cfg.rl_patience, cfg.rl_dev_trajectories) < 1
        or cfg.rl_min_delta < 0
    ):
        raise ValueError("stage-1 epochs, eval interval, patience and dev trajectories must be positive; min_delta must be non-negative")
    seed_everything(cfg.seed)
    directory = cfg.output_dir / "rl"
    directory.mkdir(parents=True, exist_ok=True)

    parts = random_position_roots()
    for name, frame in parts.items():
        frame.to_csv(cfg.data_dir / "processed" / f"rl_random_{name}.csv", index=False)
        frame.to_csv(directory / f"{name}_roots.csv", index=False)
    roots = parts["train"].sequence.tolist()
    dev_roots = parts["dev"].sequence.tolist()
    reward = Reward()
    model = Editor(reward.classifier)
    model.decision_head.requires_grad_(False)
    model.operation_pool.requires_grad_(False)
    optimizer = torch.optim.Adam(model.position_parameters(), lr=cfg.train_learning_rate)
    baseline = StepBaseline(cfg.baseline_decay)
    update_size = cfg.batch_size * cfg.gradient_accumulation
    checkpoint = cfg.model_dir / cfg.policy_ckpt
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    settings = {
        "algorithm": "position_reinforce",
        "architecture": model.architecture,
        "action_selection": "hierarchical",
        "config": asdict(cfg),
        "checkpoint_selection": "best_dev_return",
        "operation_distribution": "uniform_legal_M_I_D",
        "training_completed": False,
    }
    settings_path = directory / "settings.json"
    settings_path.write_text(
        json.dumps(settings, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    history, dev_history = [], []
    dev_history_path = directory / "dev_history.csv"
    if dev_history_path.exists():
        dev_history_path.unlink()
    best_return = reference_return = float("-inf")
    best_epoch = last_improvement_epoch = stale_epochs = 0
    actions_path = directory / "trajectories.csv"
    if actions_path.exists():
        actions_path.unlink()
    print(
        f"[RL] position REINFORCE | random_roots={len(roots)} | epochs={cfg.train_epochs} "
        f"| batch={cfg.batch_size} | update_trajectories={update_size} | updates_per_group=1 "
        f"| dev_roots={len(dev_roots)} | eval_every={cfg.rl_eval_interval}_epochs "
        f"| patience={cfg.rl_patience}_epochs | checkpoint_selection=best_dev_return "
        f"| checkpoint={checkpoint}",
        flush=True,
    )
    for epoch in range(1, cfg.train_epochs + 1):
        epoch_started = perf_counter()
        epoch_metrics = []
        order = torch.randperm(len(roots)).tolist()
        for group, start in enumerate(range(0, len(roots), update_size), 1):
            began = perf_counter()
            indices = order[start : start + update_size]
            batch_roots = [roots[index] for index in indices]
            trajectory = collect(model, batch_roots, True)
            returns, components = score_trajectories(reward, batch_roots, trajectory, baseline)
            metrics = reinforce_update(model, trajectory, optimizer, baseline, True)
            metrics.update(trajectory_metrics(trajectory, returns, components))
            metrics.update(
                epoch=epoch,
                update=group,
                seconds=perf_counter() - began,
                dev_evaluated=False,
                dev_return=float("nan"),
                best_dev_return=best_return if best_epoch else float("nan"),
                best_epoch=best_epoch,
                stale_epochs=stale_epochs,
                rl_algorithm="position_reinforce",
                **model_costs(model),
                **reward.costs(),
            )
            history.append(metrics)
            epoch_metrics.append(metrics)
            pd.DataFrame(history).to_csv(directory / "history.csv", index=False)
            for row in trajectory.records:
                row.update(
                    epoch=epoch, update=group, root_id=f"rl_train_{indices[row['root_index']] + 1:04d}"
                )
            pd.DataFrame(trajectory.records).to_csv(
                actions_path, mode="a", header=not actions_path.exists(), index=False
            )
            print_training_metrics(
                f"[RL TRAIN] {epoch:02d}/{cfg.train_epochs} | group={group} "
                f"| roots={min(start + len(indices), len(roots))}/{len(roots)}",
                metrics,
            )

        epoch_return = sum(row["return"] * row["trajectory_count"] for row in epoch_metrics) / len(roots)
        epoch_gain = sum(row["activity_gain"] * row["trajectory_count"] for row in epoch_metrics) / len(roots)
        print(
            f"[RL EPOCH] {epoch:02d}/{cfg.train_epochs} | train_return={epoch_return:+.4f} "
            f"| activity_gain={epoch_gain:+.4f} | time={perf_counter() - epoch_started:.1f}s",
            flush=True,
        )
        if epoch % cfg.rl_eval_interval and epoch != cfg.train_epochs:
            continue

        dev = evaluate_positions(model, reward, dev_roots)
        score = dev["dev_return"]
        is_best = score > best_return
        if is_best:
            best_return, best_epoch = score, epoch
            torch.save(
                {
                    "architecture": model.architecture,
                    "action_selection": "hierarchical",
                    "position": model.position_state(),
                    "epoch": epoch,
                    "dev_return": score,
                    "checkpoint_selection": "best_dev_return",
                    "config": json.loads(json.dumps(asdict(cfg), default=str)),
                },
                checkpoint,
            )

        if score > reference_return + cfg.rl_min_delta:
            reference_return, last_improvement_epoch = score, epoch
        stale_epochs = epoch - last_improvement_epoch
        stopped = stale_epochs >= cfg.rl_patience
        dev.update(
            epoch=epoch,
            train_return=epoch_return,
            best_epoch=best_epoch,
            best_dev_return=best_return,
            is_best=is_best,
            stale_epochs=stale_epochs,
            early_stopped=stopped,
        )
        dev_history.append(dev)
        pd.DataFrame(dev_history).to_csv(dev_history_path, index=False)
        history[-1].update(dev_evaluated=True, **dev)
        pd.DataFrame(history).to_csv(directory / "history.csv", index=False)
        settings.update(
            completed_epochs=epoch,
            best_epoch=best_epoch,
            best_dev_return=best_return,
            early_stopped=stopped,
            training_trajectories=epoch * len(roots),
            dev_trajectories=len(dev_history) * len(dev_roots) * cfg.rl_dev_trajectories,
        )
        settings_path.write_text(
            json.dumps(settings, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )
        print(
            f"[RL DEV] {epoch:02d}/{cfg.train_epochs} | dev_return={score:+.4f} "
            f"| trajectories={dev['dev_trajectory_count']} | best_epoch={best_epoch} "
            f"| best_return={best_return:+.4f} | no_improvement={stale_epochs}/{cfg.rl_patience}_epochs "
            f"| saved={is_best} | time={dev['dev_seconds']:.1f}s",
            flush=True,
        )
        if stopped:
            print(f"[RL] early_stop | epoch={epoch} | best_epoch={best_epoch}", flush=True)
            break
    settings["training_completed"] = True
    settings_path.write_text(
        json.dumps(settings, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(
        f"[RL] done | checkpoint={checkpoint} | best_epoch={best_epoch} | best_dev_return={best_return:+.4f} "
        f"| trajectories={epoch * len(roots)} | dev_trajectories={settings['dev_trajectories']}",
        flush=True,
    )


if __name__ == "__main__":
    train()
