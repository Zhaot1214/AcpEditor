from collections import OrderedDict
from time import perf_counter

import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn.utils.rnn import pad_sequence

from config import cfg
from dapt.encoder import ESM3Encoder
from rl.env import Action, Operation, Levenshtein, legal_action_masks

POSITION_MODULES = ("projection", "context", "root_embedding", "mutate_head", "insert_head", "delete_head")


def head(input_dim, hidden_dim, output_dim):
    return nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, output_dim))


class OperationAttentionPooling(nn.Module):
    """Learn a residue weighting for operation selection; zero init equals masked mean pooling."""

    def __init__(self, width):
        super().__init__()
        self.score = nn.Linear(width, 1, bias=False)
        nn.init.zeros_(self.score.weight)

    def forward(self, values, residues):
        mask = residues.bool()
        scores = self.score(values).squeeze(-1).masked_fill(~mask, -torch.inf)
        scores = torch.where(mask.any(1, keepdim=True), scores, torch.zeros_like(scores))
        weights = scores.softmax(dim=1).masked_fill(~mask, 0.0)
        return (weights.unsqueeze(-1) * values.masked_fill(~mask.unsqueeze(-1), 0.0)).sum(1)


def relative_labels(root, sequence):
    """Align the current sequence to its root: unchanged, substituted, or inserted."""
    labels = [0] * len(sequence)
    for tag, _, _, start, end in Levenshtein.opcodes(root, sequence):
        if tag in ("replace", "insert"):
            labels[start:end] = [1 if tag == "replace" else 2] * (end - start)
    return labels


class Editor(nn.Module):
    """Hierarchical policy: pick an operation via a 4-way head, then a position on that head."""

    architecture = "esmc_root_position_hierarchical"

    def __init__(self, classifier):
        super().__init__()
        self.architecture = f"{cfg.policy_encoder}_root_position_hierarchical"
        self.state_encoder = classifier.eval().requires_grad_(False)
        feature_dim = cfg.feature_dim
        self.encoder = ESM3Encoder.load()
        width = cfg.policy_dim
        self.projection = nn.Sequential(nn.Linear(feature_dim, width), nn.LayerNorm(width))
        self.root_embedding = nn.Embedding(3, width)
        nn.init.normal_(self.root_embedding.weight, std=0.02)
        layer = nn.TransformerEncoderLayer(
            width,
            cfg.attention_heads,
            dim_feedforward=2 * width,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.context = nn.TransformerEncoder(
            layer,
            cfg.transformer_layers,
            norm=nn.LayerNorm(width),
            enable_nested_tensor=False,
        )
        for block in self.context.layers:
            for parameter in block.parameters():
                if parameter.ndim > 1:
                    nn.init.xavier_uniform_(parameter)
        self.mutate_head = head(width + 4, width, 1)
        self.delete_head = head(width + 4, width, 1)
        self.insert_head = head(2 * width + 4, width, 1)
        self.operation_pool = OperationAttentionPooling(width)
        self.operation_head = head(width + 4, cfg.operation_hidden_dim, 4)
        self.to(cfg.device)
        self.reset_operation()

        self.feature_cache = OrderedDict()
        self.encoder_requests = 0
        self.encoder_seconds = self.decoder_seconds = 0.0
        self.encoder_sequences = self.encoder_calls = self.decoder_sequences = self.decoder_calls = 0

    def train(self, mode=True):
        super().train(mode)
        self.state_encoder.eval()
        self.encoder.eval()
        return self

    @property
    def decision_head(self):
        return self.operation_head

    def reset_operation(self):
        """Reset the operation pool and head so the initial operation distribution is uniform."""
        branch = self.decision_head
        for module in branch:
            if isinstance(module, nn.Linear):
                module.reset_parameters()
        nn.init.zeros_(branch[-1].weight)
        nn.init.zeros_(branch[-1].bias)
        nn.init.zeros_(self.operation_pool.score.weight)

    def position_parameters(self):
        return [parameter for name in POSITION_MODULES for parameter in getattr(self, name).parameters()]

    def position_state(self):
        return {
            name: {
                key: value.detach().cpu().clone() for key, value in getattr(self, name).state_dict().items()
            }
            for name in POSITION_MODULES
        }

    def restore_position(self, state):
        if set(state) != set(POSITION_MODULES):
            raise ValueError("Incompatible position policy weights")
        for name in POSITION_MODULES:
            getattr(self, name).load_state_dict(state[name], strict=True)

    def policy_state(self):
        return {
            "architecture": self.architecture,
            "action_selection": "hierarchical",
            "position": self.position_state(),
            "operation_pool": {
                name: value.detach().cpu().clone() for name, value in self.operation_pool.state_dict().items()
            },
            "operation": {
                name: value.detach().cpu().clone() for name, value in self.decision_head.state_dict().items()
            },
        }

    def restore_policy(self, state):
        if state.get("action_selection") != "hierarchical":
            raise ValueError("per-root model action selection differs from the current policy")
        if "operation" not in state or "operation_pool" not in state:
            raise ValueError("legacy per-root policy lacks the operation pool or head; rerun stage 2")
        self.restore_position(state["position"])
        self.operation_pool.load_state_dict(state["operation_pool"], strict=True)
        self.operation_head.load_state_dict(state["operation"], strict=True)

    @classmethod
    def load(cls, classifier):
        state = torch.load(cfg.model_dir / cfg.policy_ckpt, map_location="cpu", weights_only=True)
        model = cls(classifier)
        model.restore_position(state["position"])
        return model

    def clear_frozen_caches(self, clear_values=True):

        if clear_values:
            self.feature_cache.clear()
            self.encoder.amino_cache.clear()
        self.encoder_requests = 0

    @torch.no_grad()
    def frozen_features(self, sequences):
        self.encoder_requests += len(sequences)
        features = {}
        for sequence in sequences:
            if sequence in self.feature_cache:
                features[sequence] = self.feature_cache[sequence]
                self.feature_cache.move_to_end(sequence)
        missing = list(dict.fromkeys(sequence for sequence in sequences if sequence not in features))
        for start in range(0, len(missing), cfg.batch_size):
            batch = missing[start : start + cfg.batch_size]
            started = perf_counter()
            embeddings, _ = self.state_encoder.encode(batch)
            dtype = torch.bfloat16 if cfg.precision == "bf16" else torch.float32
            for sequence, values in zip(batch, embeddings):

                features[sequence] = values[: len(sequence) + 2].to(device="cpu", dtype=dtype, copy=True)
            self.encoder_seconds += perf_counter() - started
            self.encoder_sequences += len(batch)
            self.encoder_calls += 1
        for sequence in sequences:
            self.feature_cache[sequence] = features[sequence]
            self.feature_cache.move_to_end(sequence)
            while len(self.feature_cache) > cfg.policy_feature_cache_size:
                self.feature_cache.popitem(last=False)
        return pad_sequence([features[s] for s in sequences], batch_first=True).to(cfg.device).float()

    def distributions(self, sequences, roots, remaining_steps, position_only=False):

        embeddings = self.frozen_features(sequences)
        values = self.projection(embeddings)
        lengths = torch.tensor(list(map(len, sequences)), device=values.device)
        indices = torch.arange(values.shape[1], device=values.device)[None, :]
        residues = (indices > 0) & (indices <= lengths[:, None])
        tags = torch.zeros(values.shape[:2], dtype=torch.long, device=values.device)
        for row, (root, sequence) in enumerate(zip(roots, sequences)):
            tags[row, 1 : len(sequence) + 1] = torch.tensor(
                relative_labels(root, sequence), device=values.device
            )
        values = values + self.root_embedding(tags) * residues.unsqueeze(-1)
        values = self.context(values, src_key_padding_mask=indices >= lengths[:, None] + 2)
        remaining = (
            [remaining_steps] * len(sequences) if isinstance(remaining_steps, int) else remaining_steps
        )
        progress = values.new_tensor(
            [
                [
                    steps / cfg.max_steps,
                    len(sequence) / cfg.max_length,
                    Levenshtein.distance(root, sequence) / cfg.max_edit_distance,
                    (len(sequence) - len(root)) / cfg.max_edit_distance,
                ]
                for root, sequence, steps in zip(roots, sequences, remaining)
            ]
        )
        residue_values = values[:, 1:-1]
        gap_values = torch.cat((values[:, :-1], values[:, 1:]), dim=-1)
        residue_input = torch.cat(
            (residue_values, progress[:, None].expand(-1, residue_values.shape[1], -1)), -1
        )
        gap_input = torch.cat((gap_values, progress[:, None].expand(-1, gap_values.shape[1], -1)), -1)
        sites = {
            Operation.MUTATE: self.mutate_head(residue_input).squeeze(-1),
            Operation.INSERT: self.insert_head(gap_input).squeeze(-1),
            Operation.DELETE: self.delete_head(residue_input).squeeze(-1),
        }
        enabled = torch.tensor([op.name in cfg.policy_operations for op in Operation], device=values.device)
        allowed = enabled.expand(len(sequences), -1).clone()
        legal = [legal_action_masks(root, sequence) for root, sequence in zip(roots, sequences)]
        residue_masks = {}
        for op, logits in sites.items():
            choices = 1 if op == Operation.DELETE else len(cfg.amino_acids)
            mask = torch.zeros((*logits.shape, choices), dtype=torch.bool, device=values.device)
            for row, masks in enumerate(legal):
                mask[row, : len(masks[op])] = torch.tensor(masks[op], device=values.device)
            valid = mask.any(-1)
            available = valid.any(-1)
            allowed[:, op] &= available
            sites[op] = logits.masked_fill(~valid, -torch.inf)
            if op != Operation.DELETE:
                residue_masks[op] = mask
        if position_only:
            allowed[:, Operation.STOP] = False
            logits = values.new_zeros((len(sequences), 4))
        else:
            pooled = self.operation_pool(values, residues)
            logits = self.operation_head(torch.cat((pooled, progress), dim=-1))
        if not allowed.any(-1).all():
            raise ValueError("no legal operation in the current action space")
        return Categorical(logits=logits.masked_fill(~allowed, -torch.inf)), sites, allowed, residue_masks

    @torch.no_grad()
    def sample_actions(self, sequences, outputs):
        operations, sites, _, residue_masks = outputs
        selected = operations.sample()
        op_log_probs = operations.log_prob(selected)
        positions, position_terms = [], []
        for row, operation in enumerate(selected.tolist()):
            if operation == Operation.STOP:
                positions.append(-1)
                position_terms.append(op_log_probs.new_zeros(()))
            else:
                distribution = Categorical(logits=sites[Operation(operation)][row])
                position = distribution.sample()
                positions.append(position.item())
                position_terms.append(distribution.log_prob(position))
        decoded = [
            row for row, op in enumerate(selected.tolist()) if op in (Operation.MUTATE, Operation.INSERT)
        ]
        amino_acids = {}
        for start in range(0, len(decoded), cfg.batch_size):
            rows = decoded[start : start + cfg.batch_size]
            began = perf_counter()
            before_sequences, before_calls = self.encoder.amino_sequences, self.encoder.amino_calls
            logits = self.encoder.amino_logits(
                [sequences[row] for row in rows],
                [positions[row] for row in rows],
                [selected[row].item() == Operation.INSERT for row in rows],
            )
            legal = torch.stack(
                [residue_masks[Operation(selected[row].item())][row, positions[row]] for row in rows]
            )
            # MUTATE excludes the original residue; INSERT admits all legal residues.
            masked_logits = logits.masked_fill(~legal, -torch.inf)
            if cfg.mutation_decoding == "argmax" or cfg.insertion_decoding == "argmax":
                amino_tensor = masked_logits.argmax(-1)
                sampled_rows = [
                    i
                    for i, operation in enumerate(selected[rows].tolist())
                    if (cfg.insertion_decoding if operation == Operation.INSERT else cfg.mutation_decoding)
                    == "sample"
                ]
                if sampled_rows:
                    amino_tensor[sampled_rows] = Categorical(logits=masked_logits[sampled_rows]).sample()
                amino = amino_tensor.tolist()
            else:
                amino = Categorical(logits=masked_logits).sample().tolist()
            amino_acids.update({row: cfg.amino_acids[index] for row, index in zip(rows, amino)})
            self.decoder_seconds += perf_counter() - began
            self.decoder_sequences += self.encoder.amino_sequences - before_sequences
            self.decoder_calls += self.encoder.amino_calls - before_calls
        actions = [
            Action(Operation(op), positions[row], amino_acids.get(row, ""))
            for row, op in enumerate(selected.tolist())
        ]
        return actions, op_log_probs, torch.stack(position_terms)

    def action_log_probs(self, records, position_only):

        operations, sites, _, _ = self.distributions(
            [r["parent_sequence"] for r in records],
            [r["root_sequence"] for r in records],
            [r["remaining_steps"] for r in records],
            position_only,
        )
        selected = torch.tensor([Operation[r["operation"]] for r in records], device=cfg.device)
        op_terms = operations.log_prob(selected)
        position_terms = []
        for row, record in enumerate(records):
            operation = Operation[record["operation"]]
            if operation == Operation.STOP:
                position_terms.append(op_terms.new_zeros(()))
            else:
                distribution = Categorical(logits=sites[operation][row])
                position_terms.append(distribution.log_prob(selected.new_tensor(record["position"])))
        pos_terms = torch.stack(position_terms)
        return pos_terms if position_only else op_terms + pos_terms, operations.entropy()