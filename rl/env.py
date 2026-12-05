from dataclasses import dataclass
from enum import IntEnum

from rapidfuzz.distance import Levenshtein
import torch

from config import cfg


class Operation(IntEnum):
    MUTATE = 0
    INSERT = 1
    DELETE = 2
    STOP = 3


@dataclass(frozen=True)
class Action:
    operation: Operation
    position: int = -1
    amino_acid: str = ""


def edit(sequence, action):

    position, amino = action.position, action.amino_acid
    if action.operation == Operation.MUTATE:
        return sequence[:position] + amino + sequence[position + 1 :]
    if action.operation == Operation.INSERT:
        return sequence[:position] + amino + sequence[position:]
    if action.operation == Operation.DELETE:
        return sequence[:position] + sequence[position + 1 :]
    return sequence


def transition(root, sequence, action):

    child = edit(sequence, action)
    if action.operation != Operation.STOP and child == sequence:
        return None
    if not cfg.min_length <= len(child) <= cfg.max_length:
        return None
    if Levenshtein.distance(root, child) > cfg.max_edit_distance:
        return None
    return child


def legal_action_masks(root, sequence):

    length = len(sequence)
    interior = Levenshtein.distance(root, sequence) < cfg.max_edit_distance
    masks = {operation: [] for operation in (Operation.MUTATE, Operation.INSERT, Operation.DELETE)}
    for position, current in enumerate(sequence):
        masks[Operation.MUTATE].append(
            [
                amino != current
                and (
                    interior
                    or Levenshtein.distance(root, sequence[:position] + amino + sequence[position + 1 :])
                    <= cfg.max_edit_distance
                )
                for amino in cfg.amino_acids
            ]
        )
        masks[Operation.DELETE].append(
            [
                length > cfg.min_length
                and (
                    interior
                    or Levenshtein.distance(root, sequence[:position] + sequence[position + 1 :])
                    <= cfg.max_edit_distance
                )
            ]
        )
    for position in range(length + 1):
        masks[Operation.INSERT].append(
            [
                length < cfg.max_length
                and (
                    interior
                    or Levenshtein.distance(root, sequence[:position] + amino + sequence[position:])
                    <= cfg.max_edit_distance
                )
                for amino in cfg.amino_acids
            ]
        )
    return masks


@dataclass
class Rollout:
    sequences: list
    records: list
    repeat_counts: list


@torch.no_grad()
def rollout(model, roots, position_only=False):

    sequences = list(roots)
    active = list(range(len(roots)))
    records = []
    seen = [{root} for root in roots]
    repeat_counts = [0] * len(roots)
    for step in range(cfg.max_steps):
        if not active:
            break
        current = [sequences[row] for row in active]
        outputs = model.distributions(
            current, [roots[row] for row in active], cfg.max_steps - step, position_only
        )
        probabilities = outputs[0].probs.cpu().tolist()
        allowed = outputs[2].cpu().tolist()
        actions, op_terms, pos_terms = model.sample_actions(current, outputs)
        old_op, old_pos = op_terms.cpu().tolist(), pos_terms.cpu().tolist()
        next_active = []
        for local, row in enumerate(active):
            action = actions[local]
            child = transition(roots[row], sequences[row], action)
            if child is None:
                raise RuntimeError("legality mask inconsistent with the state transition")
            repeated = action.operation != Operation.STOP and child in seen[row]
            repeat_counts[row] += int(repeated)
            records.append(
                {
                    "root_index": row,
                    "root_sequence": roots[row],
                    "step": step + 1,
                    "parent_sequence": sequences[row],
                    "sequence": child,
                    "operation": action.operation.name,
                    "position": action.position,
                    "amino_acid": action.amino_acid,
                    "accepted": True,
                    "repeated": repeated,
                    "repeat_count": repeat_counts[row],
                    "remaining_steps": cfg.max_steps - step,
                    "current_length": len(sequences[row]),
                    "root_edit_distance": Levenshtein.distance(roots[row], sequences[row]),
                    "length_change": len(sequences[row]) - len(roots[row]),
                    "old_operation_log_prob": old_op[local],
                    "old_position_log_prob": old_pos[local],
                    **{f"{op.name.lower()}_probability": probabilities[local][op] for op in Operation},
                    **{f"{op.name.lower()}_allowed": allowed[local][op] for op in Operation},
                }
            )
            sequences[row] = child
            seen[row].add(child)
            if action.operation != Operation.STOP:
                next_active.append(row)
        active = next_active
    return Rollout(sequences, records, repeat_counts)