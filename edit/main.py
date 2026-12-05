import argparse
from dataclasses import asdict
import json
from math import isfinite
from pathlib import Path
from time import perf_counter
import zlib

import pandas as pd
import torch
from rapidfuzz.distance import Levenshtein

from ACP.data import clean_sequences, load_formal_roots
from ACP.reward import Reward, hydrophobic_fraction, kd_gravy, net_charge, property_scores
from ACP.reporting import sequence_diversity
from config import cfg, seed_everything
from rl.policy import Editor
from rl.train import (
    StepBaseline,
    collect,
    model_costs,
    reinforce_update,
    score_terminal_trajectories,
    trajectory_metrics,
)


def editing_root():
    """Output directory tree for the terminal-trained policy."""
    return "editing_terminal"


def save_topk_metrics(directory, root_frame, top_rows, root_activity, pools, root_rows):
    by_root = {}
    for row in top_rows:
        by_root.setdefault(row["root_id"], []).append(row)
    rows = []
    for root, initial, pool, metrics in zip(root_frame.itertuples(index=False), root_activity, pools, root_rows):
        candidates = by_root.get(root.root_id, [])
        diversity = {name: metrics[name] for name in (
            "diversity_pair_count", "diversity", "normalized_diversity",
            "unique_candidate_count", "unique_fraction", "duplicate_fraction",
        )}
        for k in sorted({1, 5, cfg.top_k}):
            selected = candidates[:k]
            count = len(selected)
            values = {
                "root_id": root.root_id,
                "k": k,
                "available_count": count,
                "complete": count == k,
                "pool_candidate_count": len(pool),
                "diversity_scope": "candidate_pool",
                **diversity,
            }
            if selected:
                for name in (
                    "activity",
                    "structure",
                    "utility_gain",
                    "net_charge",
                    "hydrophobic_fraction",
                    "kd_gravy",
                    "charge_score",
                    "hydrophobicity_score",
                    "edit_distance",
                    "training_return",
                ):
                    values[f"mean_{name}"] = sum(row[name] for row in selected) / count
                values["activity_gain"] = values["mean_activity"] - initial
                values["length_change"] = (
                    sum(len(row["sequence"]) - len(root.sequence) for row in selected) / count
                )
            rows.append(values)
    frame = pd.DataFrame(rows)
    frame.to_csv(directory / "root_topk_metrics.csv", index=False)
    summary = frame.drop(columns="root_id").groupby("k").mean(numeric_only=True)
    summary["diversity_scope"] = "candidate_pool"
    summary.to_csv(directory / "topk_summary.csv")


def save_results(directory, root_frame, pools, reward):

    candidate_rows, top_rows, root_rows = [], [], []
    roots = root_frame.sequence.tolist()
    root_activity = reward.activity(roots)
    root_utility = reward.utility(roots, roots)
    for index, row in enumerate(root_frame.itertuples(index=False)):
        pool = pools[index]
        candidates = sorted(
            enumerate(pool), key=lambda item: (-item[1]["activity"], item[1]["sequence"], item[0])
        )
        for rank, (visit_index, candidate) in enumerate(candidates, 1):
            sequence, activity = candidate["sequence"], candidate["activity"]
            entry = {
                "root_id": row.root_id,
                "root_sequence": row.sequence,
                "sequence": sequence,
                "rank": rank,
                "activity": activity,
                "edit_distance": Levenshtein.distance(row.sequence, sequence),
                "is_original": sequence == row.sequence,
                "selection_score": activity,
                "selection_metric": "activity",
                "visit_index": visit_index,
                "trajectory": candidate.get("trajectory", 0),
                "selected_step": candidate.get("selected_step", candidate.get("step", 0)),
                "terminal_operation": candidate.get("terminal_operation", ""),
            }
            candidate_rows.append(entry)
            if rank <= cfg.top_k:
                top_rows.append(dict(entry))
        selected = candidates[: cfg.top_k]
        root_rows.append(
            {
                "root_id": row.root_id,
                "root_sequence": row.sequence,
                "root_activity": root_activity[index],
                "root_utility": root_utility[index],
                "candidate_count": len(pool),
                "total_candidate_count": len(pool),
                "top_count": len(selected),
                "diversity_scope": "candidate_pool",
                **sequence_diversity([item["sequence"] for item in pool]),
                "best_activity": max((item["activity"] for item in pool), default=float("nan")),
                "best_activity_gain": max((item["activity"] for item in pool), default=float("nan"))
                - root_activity[index],
                "mean_top_activity": (
                    sum(value["activity"] for _, value in selected) / len(selected)
                    if selected
                    else float("nan")
                ),
                "mean_top_activity_gain": (
                    sum(value["activity"] for _, value in selected) / len(selected) - root_activity[index]
                    if selected
                    else float("nan")
                ),
            }
        )

    selected_sequences = [row["sequence"] for row in top_rows]
    if top_rows:
        selected_roots = [row["root_sequence"] for row in top_rows]
        folds = reward.structure.assess(selected_sequences)
        utilities = reward.utility(selected_sequences, selected_roots)
        return_components = reward.reward_terms(selected_roots, selected_sequences)
        training_returns = [sum(row[key] for key in (
            "activity_gain", "charge_return", "hydrophobicity_return", "structure_return"
        )) for row in return_components]
        root_by_id = {row["root_id"]: row for row in root_rows}
        for row, fold, utility, training_return, components in zip(
            top_rows,
            folds,
            utilities,
            training_returns,
            return_components,
        ):
            charge, hydro = property_scores(row["sequence"], len(row["root_sequence"]))
            row.update(
                {
                    "net_charge": net_charge(row["sequence"]),
                    "hydrophobic_fraction": hydrophobic_fraction(row["sequence"]),
                    "kd_gravy": kd_gravy(row["sequence"]),
                    "charge_score": charge,
                    "hydrophobicity_score": hydro,
                    **fold,
                    "utility": utility,
                    "utility_gain": utility - root_by_id[row["root_id"]]["root_utility"],
                    "activity_probability_gain": components["activity_probability_gain"],
                    "activity_logit_gain": components["activity_logit_gain"],
                    "activity_return": components["activity_gain"],
                    "training_return": training_return,
                }
            )
        top_frame = pd.DataFrame(top_rows)

        means = top_frame.groupby("root_id")[
            [
                "structure",
                "utility_gain",
                "activity_return",
                "training_return",
            ]
        ].mean()
        for row in root_rows:
            if row["root_id"] in means.index:
                row.update({f"mean_top_{name}": value for name, value in means.loc[row["root_id"]].items()})

    candidate_columns = [
        "root_id",
        "root_sequence",
        "sequence",
        "rank",
        "activity",
        "edit_distance",
        "is_original",
        "selection_score",
        "selection_metric",
        "visit_index",
        "trajectory",
        "selected_step",
        "terminal_operation",
    ]
    top_columns = candidate_columns + [
        "net_charge",
        "hydrophobic_fraction",
        "kd_gravy",
        "charge_score",
        "hydrophobicity_score",
        "structure",
        "helix_score",
        "beta_score",
        "mean_plddt",
        "utility",
        "utility_gain",
        "activity_probability_gain",
        "activity_logit_gain",
        "activity_return",
        "training_return",
    ]
    pd.DataFrame(candidate_rows, columns=candidate_columns).to_csv(directory / "candidates.csv", index=False)
    pd.DataFrame(top_rows, columns=top_columns).to_csv(directory / "top_candidates.csv", index=False)
    root_metrics = pd.DataFrame(root_rows).reindex(
        columns=[
            "root_id",
            "root_sequence",
            "root_activity",
            "root_utility",
            "candidate_count",
            "total_candidate_count",
            "top_count",
            "best_activity",
            "best_activity_gain",
            "mean_top_activity",
            "mean_top_activity_gain",
            "mean_top_structure",
            "mean_top_utility_gain",
            "mean_top_activity_return",
            "mean_top_training_return",
            "diversity_scope",
            "diversity_pair_count",
            "diversity",
            "normalized_diversity",
            "unique_candidate_count",
            "unique_fraction",
            "duplicate_fraction",
        ]
    )
    root_metrics.to_csv(directory / "root_metrics.csv", index=False)
    summary = {
        "root_count": len(roots),
        "roots_with_candidates": int((root_metrics.candidate_count > 0).sum()),
        "roots_with_full_top": int((root_metrics.top_count >= cfg.top_k).sum()),
        "coverage": float((root_metrics.candidate_count > 0).mean()),
        "mean_candidate_count": root_metrics.candidate_count.mean(),
        "mean_best_activity_gain": root_metrics.best_activity_gain.mean(),
        "mean_top_activity": root_metrics.mean_top_activity.mean(),
        "mean_top_activity_gain": root_metrics.mean_top_activity_gain.mean(),
        "mean_top_structure": root_metrics.mean_top_structure.mean(),
        "mean_top_utility_gain": root_metrics.mean_top_utility_gain.mean(),
        "mean_top_activity_return": root_metrics.mean_top_activity_return.mean(),
        "mean_top_training_return": root_metrics.mean_top_training_return.mean(),
        "diversity_scope": "candidate_pool",
        "diversity": root_metrics.diversity.mean(),
        "normalized_diversity": root_metrics.normalized_diversity.mean(),
        "unique_fraction": root_metrics.unique_fraction.mean(),
        "duplicate_fraction": root_metrics.duplicate_fraction.mean(),
        "mean_diversity_pair_count": root_metrics.diversity_pair_count.mean(),
        "roots_with_diversity": int(root_metrics.diversity_pair_count.gt(0).sum()),
        "mean_pool_candidate_count": root_metrics.total_candidate_count.mean(),
    }
    pd.DataFrame([summary]).to_csv(directory / "summary.csv", index=False)
    save_topk_metrics(directory, root_frame, top_rows, root_activity, pools, root_rows)
    return summary


def append_rows(path, rows):

    pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)


def root_records(trajectory, root_id, offset, stage, update_group):
    for row in trajectory.records:
        row.update(
            root_id=root_id, trajectory=offset + row["root_index"] + 1, stage=stage, update_group=update_group
        )
    return trajectory.records


def endpoint_rows(trajectory, components, returns, root_id, root, offset, stage):
    return [
        {
            "root_id": root_id,
            "root_sequence": root,
            "sequence": sequence,
            "trajectory": offset + index + 1,
            "stage": stage,
            "training_return": returns[index],
            **components[index],
        }
        for index, sequence in enumerate(trajectory.sequences)
    ]


def record_path_candidates(trajectory, activities, root_id, root, offset, stage="frozen"):

    paths = [[] for _ in trajectory.sequences]
    for row, activity in zip(trajectory.records, activities[1:]):

        row.update(
            {
                name: float("nan")
                for name in (
                    "step_fast_return",
                    "step_reward",
                    "reward_to_go",
                    "baseline",
                    "advantage",
                    "terminal_structure_return",
                )
            }
        )
        row.update(
            activity=activity,
            activity_gain=activity - activities[0],
            old_amino_acid=(
                row["parent_sequence"][row["position"]] if row["operation"] in ("MUTATE", "DELETE") else ""
            ),
            new_amino_acid=(row["amino_acid"] if row["operation"] in ("MUTATE", "INSERT") else ""),
        )
        paths[row["root_index"]].append(row)
    candidates = []
    for index, path in enumerate(paths):
        for row in path:
            row.update(
                terminal=row is path[-1],
                selected_step=row["step"],
                terminal_step=path[-1]["step"],
                terminal_sequence=trajectory.sequences[index],
            )
            candidates.append(
                {
                    "root_id": root_id,
                    "root_sequence": root,
                    "sequence": row["sequence"],
                    "trajectory": offset + index + 1,
                    "stage": stage,
                    "activity": row["activity"],
                    "activity_gain": row["activity_gain"],
                    "activity_probability_gain": row["activity_gain"],
                    **{
                        name: float("nan")
                        for name in (
                            "training_return",
                            "activity_logit_gain",
                            "charge_return",
                            "hydrophobicity_return",
                            "structure_return",
                        )
                    },
                    "selected_step": row["step"],
                    "terminal_step": path[-1]["step"],
                    "terminal_sequence": trajectory.sequences[index],
                    "selection_metric": "activity",
                }
            )
    return candidates


def save_terminal_summary(directory):
    terminals = pd.read_csv(directory / "trajectories.csv")
    terminals = terminals[terminals.terminal]
    summary = terminals.groupby("root_id").agg(
        raw_terminal_count=("sequence", "size"),
        unique_terminal_count=("sequence", "nunique"),
        mean_terminal_step=("terminal_step", "mean"),
        stop_fraction=("operation", lambda values: values.eq("STOP").mean()),
    )
    summary.to_csv(directory / "terminal_summary.csv")


def save_candidate_paths(directory, source="frozen_candidates.csv"):

    candidates = pd.read_csv(directory / "candidates.csv")
    visits = pd.read_csv(directory / source)
    ranks = candidates[["root_id", "trajectory", "selected_step", "sequence", "rank"]].rename(
        columns={"sequence": "selected_sequence"}
    )
    destinations = (
        visits[["root_id", "trajectory", "selected_step", "sequence", "activity"]]
        .rename(columns={"sequence": "selected_sequence", "activity": "selected_activity"})
        .merge(
            ranks, on=["root_id", "trajectory", "selected_step", "selected_sequence"], validate="one_to_one"
        )
    )
    visited = pd.read_csv(directory / "trajectories.csv").drop(columns="selected_step")

    paths = visited.merge(destinations, on=["root_id", "trajectory"])
    paths = paths.loc[paths.step <= paths.selected_step].sort_values(
        ["root_id", "rank", "trajectory", "selected_step", "step"]
    )
    paths.to_csv(directory / "candidate_paths.csv", index=False)
    paths.loc[paths["rank"] <= cfg.top_k].to_csv(directory / "top_candidate_paths.csv", index=False)

    for name in ("candidates.csv", "top_candidates.csv"):
        frame = pd.read_csv(directory / name)
        frame["source_trajectories"] = frame.trajectory.map(lambda value: json.dumps([int(value)]))
        frame["source_states"] = frame.apply(
            lambda row: json.dumps([{"trajectory": int(row.trajectory), "step": int(row.selected_step)}]),
            axis=1,
        )
        frame.to_csv(directory / name, index=False)


def edit_group(model, reward, root_frame, group, seed, directory=None, phase="all"):
    """Adapt an independent policy per root, then sample frozen candidate paths."""
    from ACP.reporting import reset_caches, write_costs

    if cfg.online_trajectories % cfg.online_batch_size:
        raise ValueError("online_trajectories must be a multiple of online_batch_size")
    directory = directory or cfg.output_dir / editing_root() / group / str(seed)
    directory.mkdir(parents=True, exist_ok=True)
    reset_caches(reward)
    model.clear_frozen_caches(clear_values=False)
    model.encoder.amino_requests = model.encoder.amino_sequences = model.encoder.amino_calls = 0
    model.encoder_seconds = model.decoder_seconds = 0.0
    model.encoder_sequences = model.encoder_calls = model.decoder_sequences = model.decoder_calls = 0
    started = perf_counter()
    position_initial = model.position_state()
    groups = cfg.online_trajectories // cfg.online_batch_size
    settings = {
        "group": group,
        "seed": seed,
        "config": asdict(cfg),
        "policy_architecture": model.architecture,
        "action_selection": "hierarchical",
        "algorithm": "terminal_rloo_reinforce",
        "phase": phase,
        "frozen_generation_completed": False,
        "training_trajectories_per_root": cfg.online_trajectories,
        "training_budget_scope": "fixed_per_root",
        "checkpoint_selection": ("saved_per_root_policy" if phase == "generate" else
                                 "best_terminal_batch_return" if groups else "no_stage2_adaptation"),
        "selection_metric_stage2": "terminal_batch_mean_utility_return",
        "frozen_trajectories_per_root": cfg.frozen_trajectories,
        "candidate_source": "frozen_terminal_states",
        "selection_metric": "activity",
        "position_checkpoint": (str(cfg.model_dir / cfg.policy_ckpt)
                                if cfg.policy_position_pretrained else None),
    }
    settings_path = directory / "settings.json"
    settings_path.write_text(
        json.dumps(settings, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    train_paths = [
        directory / name for name in ("history.csv", "training_trajectories.csv", "training_candidates.csv")
    ]
    selection_path = directory / "selection.csv"
    frozen_paths = [
        directory / name
        for name in (
            "trajectories.csv",
            "frozen_candidates.csv",
            "candidate_paths.csv",
            "top_candidate_paths.csv",
        )
    ]
    for path in (
        train_paths + [selection_path]
        if phase == "train"
        else frozen_paths if phase == "generate" else train_paths + [selection_path] + frozen_paths
    ):
        if path.exists():
            path.unlink()
    print(
        f"[EDIT {group}/{seed}] roots={len(root_frame)} | phase={phase} | train={cfg.online_trajectories} "
        f"| group_size={cfg.online_batch_size} | updates_per_group=1 "
        f"| frozen={cfg.frozen_trajectories} "
        f"| position_lr={cfg.pos_lr:g} | train_position={cfg.train_position} "
        f"| action_selection=hierarchical | selection_batch={cfg.online_batch_size} "
        f"| checkpoint_selection={settings['checkpoint_selection']}",
        flush=True,
    )
    pools, adaptation_costs = [], []
    for root_number, row in enumerate(root_frame.itertuples(index=False), 1):
        root_started = perf_counter()
        root = row.sequence
        policy_dir = directory / "policies" / row.root_id
        policy_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = policy_dir / "policy.pt"

        root_seed = (seed + zlib.crc32(root.encode("ascii"))) % (2**32)
        baseline = StepBaseline(cfg.online_baseline_decay)
        if phase in ("all", "train"):
            cost_before = {**model_costs(model), **reward.costs()}
            adaptation_started = perf_counter()
            seed_everything(root_seed)
            model.restore_position(position_initial)
            model.reset_operation()
            # Each root starts from the same position weights and owns its optimizer.
            for parameter in model.position_parameters():
                parameter.requires_grad_(cfg.train_position and groups > 0)
            model.decision_head.requires_grad_(groups > 0)
            model.operation_pool.requires_grad_(groups > 0)
            optimizer = None
            if groups:
                parameter_groups = [
                    {
                        "params": [*model.decision_head.parameters(), *model.operation_pool.parameters()],
                        "lr": cfg.op_lr,
                    }
                ]
                if cfg.train_position:
                    parameter_groups.append({"params": model.position_parameters(), "lr": cfg.pos_lr})
                optimizer = torch.optim.Adam(parameter_groups)
            model.train()
            root_metrics = []
            best_state, best_update = None, 0
            best_return = float("-inf")
            update = sampled_trajectories = 0
            for update in range(1, groups + 1):
                began = perf_counter()
                offset = (update - 1) * cfg.online_batch_size
                roots = [root] * cfg.online_batch_size
                trajectory = collect(model, roots, False)
                returns, components = score_terminal_trajectories(reward, roots, trajectory)
                mean_return = sum(returns) / len(returns)
                if not isfinite(mean_return):
                    raise FloatingPointError("non-finite mean return in stage-2 group")
                sampled_trajectories = offset + len(roots)
                saved = mean_return > best_return
                if saved:
                    best_return, best_update = mean_return, update - 1
                    best_state = model.policy_state()
                metrics = reinforce_update(model, trajectory, optimizer, baseline, False)
                metrics.update(trajectory_metrics(trajectory, returns, components))
                root_metrics.append(metrics)
                append_rows(selection_path, [{
                    "root_id": row.root_id, "update_group": update,
                    "training_trajectories": sampled_trajectories, "batch_return": mean_return,
                    "best_return": best_return, "best_policy_adam_updates": best_update, "saved": saved,
                }])
                metrics.update(
                    root_id=row.root_id,
                    update_group=update,
                    trajectories=offset + len(roots),
                    cumulative_adam_updates=update,
                    best_mean_return=best_return if best_state is not None else float("nan"),
                    best_update_group=best_update,
                    seconds=perf_counter() - began,
                    rl_algorithm="terminal_rloo_reinforce",
                    **model_costs(model),
                    **reward.costs(),
                )
                append_rows(train_paths[0], [metrics])
                append_rows(train_paths[1], root_records(trajectory, row.root_id, offset, "train", update))
                append_rows(
                    train_paths[2],
                    endpoint_rows(trajectory, components, returns, row.root_id, root, offset, "train"),
                )

            if best_state is not None:
                model.restore_policy(best_state)

            if not cfg.train_position:
                frozen = model.position_state()
                if any(not torch.equal(value, frozen[name][key])
                       for name, module in position_initial.items() for key, value in module.items()):
                    raise RuntimeError("frozen position modules changed during training")
            selection = {
                "best_update_group": best_update,
                "best_mean_return": best_return if best_state is not None else float("nan"),
                "selected_policy_adam_updates": best_update if best_state is not None else update,
                "selected_training_trajectories": (best_update if best_state is not None else update) * cfg.online_batch_size,
                "completed_update_groups": update,
            }
            cost_after = {**model_costs(model), **reward.costs()}
            root_cost = {key: cost_after[key] - cost_before[key] for key in cost_before}
            root_cost.update(
                root_id=row.root_id,
                elapsed_seconds=perf_counter() - adaptation_started,
                training_trajectories=sampled_trajectories,
                adam_updates=update,
                **selection,
            )
            state = model.policy_state()
            state["training_costs"] = root_cost
            state.update(
                root_id=row.root_id,
                root_sequence=root,
                search_seed=seed,
                training_trajectories=sampled_trajectories,
                root_seed=root_seed,
                checkpoint_selection=settings["checkpoint_selection"],
                config=json.loads(json.dumps(settings["config"], default=str)),
                **selection,
                source_position_checkpoint=settings["position_checkpoint"],
            )
            torch.save(state, checkpoint)
            del optimizer
        else:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if state["root_sequence"] != root or state["search_seed"] != seed:
                raise ValueError(f"per-root model does not match the current root/seed: {checkpoint}")
            model.restore_policy(state)
        adaptation_costs.append(state["training_costs"])
        pd.DataFrame(adaptation_costs).to_csv(directory / "adaptation_costs.csv", index=False)
        if phase in ("all", "generate"):
            # Freeze both heads and use a separate random stream for final candidates.

            seed_everything((root_seed + 1_000_003) % (2**32))
            model.requires_grad_(False)
            model.eval()
            pool = []
            for offset in range(0, cfg.frozen_trajectories, cfg.batch_size):
                roots = [root] * min(cfg.batch_size, cfg.frozen_trajectories - offset)
                trajectory = collect(model, roots, False)
                root_records(trajectory, row.root_id, offset, "frozen", 0)
                activities = reward.activity(
                    [root, *[record["sequence"] for record in trajectory.records]]
                )
                candidates = record_path_candidates(trajectory, activities, row.root_id, root, offset)
                candidates = [row for row in candidates if row["selected_step"] == row["terminal_step"]]
                append_rows(frozen_paths[0], trajectory.records)
                append_rows(frozen_paths[1], candidates)
                pool.extend(candidates)
            pools.append(pool)
        if phase in ("all", "train"):
            count = sum(metric["trajectory_count"] for metric in root_metrics)
            avg_return = (sum(metric["return"] * metric["trajectory_count"] for metric in root_metrics) / count
                          if count else float("nan"))
            avg_activity = (
                sum(metric["activity_gain"] * metric["trajectory_count"] for metric in root_metrics) / count
                if count else float("nan")
            )
            training_summary = (
                f" | trajectories={count} | return={avg_return:+.4f} | activity_gain={avg_activity:+.4f}"
                f" | selected_train={state['selected_training_trajectories']}"
            )
        else:
            training_summary = ""
        frozen_summary = f" | frozen_candidates={len(pools[-1])}" if phase in ("all", "generate") else ""
        print(
            f"[EDIT {group}/{seed}] root={root_number}/{len(root_frame)} | id={row.root_id}"
            f"{training_summary}{frozen_summary} | time={perf_counter() - root_started:.1f}s",
            flush=True,
        )
    if phase == "train":
        settings["actual_training_trajectories"] = sum(
            row["training_trajectories"] for row in adaptation_costs
        )
        settings_path.write_text(
            json.dumps(settings, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )
        write_costs(directory, reward, started)
        print(f"[EDIT] adaptation done | policies={len(root_frame)} | directory={directory}", flush=True)
        return None
    save_terminal_summary(directory)
    summary = save_results(directory, root_frame, pools, reward)
    save_candidate_paths(directory)
    settings["frozen_generation_completed"] = True
    settings["actual_training_trajectories"] = sum(row["training_trajectories"] for row in adaptation_costs)
    settings_path.write_text(
        json.dumps(settings, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    write_costs(directory, reward, started)
    costs_path = directory / "costs.csv"
    costs = pd.read_csv(costs_path)

    if phase == "generate":
        training = pd.DataFrame(adaptation_costs).sum(numeric_only=True)
        training_sequences = set()
        if cfg.online_trajectories:
            visited = pd.read_csv(train_paths[1], usecols=["parent_sequence", "sequence"])
            training_sequences = set(visited.parent_sequence) | set(visited.sequence)
        costs["oracle_unique_sequences"] = len(training_sequences | set(reward.activity_cache))
        for key in ("elapsed_seconds", *reward.costs()):
            costs[f"generation_{key}"] = costs[key]
            costs[key] = costs[key] + training.get(key, 0)
    costs["cost_scope"] = "adaptation_and_generation"
    costs["training_trajectories"] = sum(row["training_trajectories"] for row in adaptation_costs)
    costs["frozen_trajectories"] = len(root_frame) * cfg.frozen_trajectories
    for key, value in model_costs(model).items():

        costs[key] = value + (training.get(key, float("nan")) if phase == "generate" else 0)
    costs.to_csv(costs_path, index=False)
    print(
        f"[EDIT {group}/{seed}] done | coverage={summary['coverage']:.1%} "
        f"| best_activity_gain={summary['mean_best_activity_gain']:+.4f} "
        f"| top_utility_gain={summary['mean_top_utility_gain']:+.4f}",
        flush=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--groups",
        nargs="+",
        choices=("positive", "negative", "random"),
        default=["positive", "negative", "random"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=list(cfg.search_seeds))
    parser.add_argument("--input", type=Path, help="custom root CSV with a sequence column")
    parser.add_argument(
        "--phase",
        choices=("all", "train", "generate"),
        default="all",
        help="adapt per root then freeze and generate; generate only loads saved per-root policies",
    )
    parser.add_argument("--root-limit", type=int, help="Limit each root group for a short run")
    parser.add_argument("--output-dir", type=Path, default=cfg.output_dir)
    parser.add_argument("--quick", action="store_true", help="Use one small adaptation and generation batch")
    args = parser.parse_args()
    if args.root_limit is not None and args.root_limit < 1:
        parser.error("--root-limit must be positive")
    if args.quick:
        if args.output_dir.resolve() == cfg.output_dir.resolve():
            parser.error("--quick requires a separate --output-dir")
        cfg.online_trajectories = cfg.online_batch_size
        cfg.frozen_trajectories = cfg.batch_size
        cfg.max_steps = 2
    cfg.output_dir = args.output_dir.resolve()
    seed_everything(cfg.seed)
    reward = Reward()
    model = Editor.load(reward.classifier)
    initial = model.position_state()
    if args.input:
        sequences = clean_sequences(pd.read_csv(args.input).sequence.tolist())
        if not sequences:
            raise ValueError("custom roots must contain valid 6-50 residue sequences")
        frames = {
            "custom": pd.DataFrame(
                {"root_id": [f"custom_{i + 1:04d}" for i in range(len(sequences))], "sequence": sequences}
            )
        }
    else:
        formal = load_formal_roots()
        frames = {name: formal[name] for name in args.groups}
    summaries = []
    for group, frame in frames.items():
        if args.root_limit is not None:
            frame = frame.head(args.root_limit)
        for seed in args.seeds:
            model.restore_position(initial)
            summary = edit_group(model, reward, frame, group, seed, phase=args.phase)
            if summary is not None:
                summaries.append({"group": group, "seed": seed, **summary})
    if summaries:
        pd.DataFrame(summaries).to_csv(cfg.output_dir / editing_root() / "summary.csv", index=False)


if __name__ == "__main__":
    main()
