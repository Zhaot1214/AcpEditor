from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
import torch
from torch import nn

from ACP.scoring import logit_margins, probs_from_logits
from config import cfg

CLASSIFIER_ARCHITECTURE = "esmc_frozen_meanmax_cnn"


def masked_pool(embeddings: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:

    if embeddings.ndim != 3 or mask.shape != embeddings.shape[:2] or mask.dtype != torch.bool:
        raise ValueError("Expected embeddings [B,L,D] and a bool residue mask [B,L]")
    lengths = mask.sum(dim=1)
    if not torch.all(lengths > 0):
        raise ValueError("Classifier cannot pool an empty sequence")
    values = embeddings.float()
    weights = mask.unsqueeze(-1)
    mean = (values * weights).sum(dim=1) / lengths.unsqueeze(-1).to(values.dtype)
    maximum = values.masked_fill(~weights, -torch.inf).amax(dim=1)
    return torch.cat((mean, maximum), dim=1)


class ClassifierHead(nn.Module):

    def __init__(
        self,
        feature_dim: int | None = None,
        hidden: int | None = None,
        dropout: float | None = None,
        local_hidden: int | None = None,
        local_channels: int | None = None,
    ):
        super().__init__()
        feature_dim = cfg.feature_dim if feature_dim is None else int(feature_dim)
        hidden = cfg.classifier_hidden_dim if hidden is None else int(hidden)
        dropout = cfg.classifier_dropout if dropout is None else float(dropout)
        local_hidden = cfg.classifier_local_hidden if local_hidden is None else int(local_hidden)
        local_channels = cfg.classifier_local_channels if local_channels is None else int(local_channels)
        if min(feature_dim, hidden, local_hidden, local_channels) <= 0 or not 0 <= dropout < 1:
            raise ValueError("Invalid classifier head configuration")
        self.config = {
            "feature_dim": feature_dim,
            "hidden": hidden,
            "dropout": dropout,
            "local_hidden": local_hidden,
            "local_channels": local_channels,
        }
        self.local_projection = nn.Sequential(
            nn.LayerNorm(feature_dim), nn.Linear(feature_dim, local_hidden), nn.GELU()
        )
        self.convolutions = nn.ModuleList(
            [nn.Conv1d(local_hidden, local_channels, kernel_size=k, padding=k // 2) for k in (3, 5)]
        )

        fused_dim = 2 * feature_dim + 2 * local_channels
        self.classifier = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 2),
        )

    def forward(self, embeddings: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        global_features = masked_pool(embeddings, mask)

        local = (
            self.local_projection(embeddings.float()).masked_fill(~mask.unsqueeze(-1), 0.0).transpose(1, 2)
        )
        local_features = [
            nn.functional.gelu(conv(local)).masked_fill(~mask.unsqueeze(1), -torch.inf).amax(-1)
            for conv in self.convolutions
        ]
        return self.classifier(torch.cat([global_features, *local_features], dim=-1))


class ACPClassifier(nn.Module):

    def __init__(self, head_config=None):
        super().__init__()
        self.encoder_name = cfg.classifier_name
        self.encoder_backend = cfg.classifier_backend
        from esm.models.esmc import ESMC

        self.architecture = CLASSIFIER_ARCHITECTURE
        self.backbone = ESMC.from_pretrained(cfg.classifier_name, device=torch.device("cpu"))
        self.tokenizer = self.backbone.tokenizer
        feature_dim = cfg.feature_dim
        self.backbone.to(cfg.device)
        if cfg.precision == "bf16" and cfg.device.startswith("cuda"):
            self.backbone.to(dtype=torch.bfloat16)
        self.backbone.eval().requires_grad_(False)
        self.head = ClassifierHead(**(head_config or {"feature_dim": feature_dim})).to(cfg.device)
        if self.head.config["feature_dim"] != feature_dim:
            raise ValueError("Classifier head input dimension differs from the encoder")
        self.calibration_temperature = 1.0
        self.temperature = 1.0
        self.platt_slope = 1.0
        self.platt_intercept = 0.0
        self.reward_scale = 1.0
        self.threshold = 0.5

    @torch.no_grad()
    def encode(self, sequences):
        sequences = list(sequences)
        if not sequences or any(not s or set(s) - set(cfg.amino_acids) for s in sequences):
            raise ValueError("Expected nonempty standard amino-acid sequences")
        rows = [torch.tensor(self.tokenizer.encode(s, add_special_tokens=True)) for s in sequences]
        tokens = nn.utils.rnn.pad_sequence(
            rows, batch_first=True, padding_value=self.tokenizer.pad_token_id
        ).to(cfg.device)
        lengths = torch.tensor(list(map(len, sequences)), device=cfg.device)
        positions = torch.arange(tokens.shape[1], device=cfg.device)[None, :]

        mask = (positions > 0) & (positions <= lengths[:, None])
        use_bf16 = cfg.precision == "bf16" and cfg.device.startswith("cuda")
        with torch.autocast("cuda" if use_bf16 else "cpu", enabled=use_bf16, dtype=torch.bfloat16):
            valid = tokens.ne(self.tokenizer.pad_token_id)
            embeddings = self.backbone(tokens, sequence_id=valid).embeddings
        return embeddings.float(), mask

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, sequences: Iterable[str]) -> torch.Tensor:
        embeddings, residue_mask = self.encode(sequences)
        logits = self.head(embeddings, residue_mask)
        if not torch.isfinite(logits).all():
            raise RuntimeError("Classifier produced non-finite logits")
        return logits

    @torch.no_grad()
    def residue_features(self, sequences: list[str]) -> list[torch.Tensor]:

        rows = []
        for start in range(0, len(sequences), cfg.encoder_batch):
            batch = sequences[start : start + cfg.encoder_batch]
            embeddings, residue_mask = self.encode(batch)
            dtype = torch.bfloat16 if cfg.precision == "bf16" else torch.float32
            rows.extend(
                values[mask].to(device="cpu", dtype=dtype) for values, mask in zip(embeddings, residue_mask)
            )
        return rows

    @torch.inference_mode()
    def predict_logits(self, sequences: list[str]) -> np.ndarray:

        if not sequences:
            return np.empty((0, 2), dtype=np.float32)
        self.eval()
        rows = []
        for start in range(0, len(sequences), cfg.encoder_batch):
            logits = self(sequences[start : start + cfg.encoder_batch])
            rows.append(logits.float().cpu().numpy())
        return np.concatenate(rows, axis=0)

    @torch.inference_mode()
    def predict_energy(self, sequences: list[str]) -> list[float]:

        return self.predict_scores(sequences)[1]

    @torch.inference_mode()
    def predict_scores(self, sequences: list[str]) -> tuple[list[float], list[float]]:
        logits = self.predict_logits(sequences)
        energies = logit_margins(logits) / self.temperature
        return probs_from_logits(logits, self.temperature, self.platt_slope, self.platt_intercept).tolist(), energies.tolist()

    @torch.inference_mode()
    def predict(self, sequences: list[str]) -> list[float]:
        return self.predict_scores(sequences)[0]

    def checkpoint(self, threshold: float, temperature: float, reward_scale: float) -> dict:
        return {
            "architecture": self.architecture,
            "encoder_name": self.encoder_name,
            "head": {name: value.detach().cpu().clone() for name, value in self.head.state_dict().items()},
            "head_config": dict(self.head.config),
            "threshold": float(threshold),
            "temperature": float(temperature),
            "platt_slope": float(self.platt_slope),
            "platt_intercept": float(self.platt_intercept),
            "diagnostic_temperature": self.calibration_temperature,
            "reward_scale": float(reward_scale),
        }

    def load_weights(self, state: dict):
        if state.get("head_config") != self.head.config or state["encoder_name"] != self.encoder_name:
            raise ValueError("Classifier checkpoint configuration differs from the instantiated model")

        self.head.load_state_dict(state["head"], strict=True)
        self.threshold = float(state["threshold"])
        self.temperature = float(state["temperature"])
        self.platt_slope = float(state.get("platt_slope", 1.0))
        self.platt_intercept = float(state.get("platt_intercept", 0.0))
        self.calibration_temperature = float(state["diagnostic_temperature"])
        self.reward_scale = float(state["reward_scale"])
        if (
            not 0 <= self.threshold <= 1
            or not math.isfinite(self.temperature)
            or self.temperature <= 0
            or not math.isfinite(self.platt_slope)
            or self.platt_slope <= 0
            or not math.isfinite(self.platt_intercept)
            or not math.isfinite(self.reward_scale)
            or self.reward_scale <= 0
        ):
            raise ValueError("Classifier checkpoint has invalid calibration parameters")

    @classmethod
    def load(cls):
        state = torch.load(
            cfg.model_dir / cfg.classifier_ckpt, map_location="cpu", weights_only=True
        )
        model = cls(head_config=state["head_config"])
        model.load_weights(state)
        return model.eval().requires_grad_(False)