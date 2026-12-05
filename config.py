import os
import warnings
from dataclasses import dataclass
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

warnings.filterwarnings(
    "ignore",
    message=r"urllib3 \(.+\) or chardet \(.+\)/charset_normalizer \(.+\) doesn't match a supported version!",
    module=r"requests",
)

project_dir = Path(__file__).resolve().parent


@dataclass
class Config:

    data_dir: Path = project_dir / "data"
    model_dir: Path = project_dir / "models"
    output_dir: Path = project_dir / "outputs"

    device: str = "cuda"
    seed: int = 42
    precision: str = "bf16"

    classifier_backend: str = "esmc"
    classifier_name: str = "esmc_600m"
    policy_encoder: str = "esmc"
    classifier_update_formal_roots: bool = True
    policy_position_pretrained: bool = True
    feature_dim: int = 1152
    classifier_hidden_dim: int = 128
    classifier_dropout: float = 0.5
    classifier_local_hidden: int = 128
    classifier_local_channels: int = 64
    classifier_batch_size: int = 64
    encoder_batch: int = 128
    classifier_learning_rate: float = 1e-4
    classifier_weight_decay: float = 0.01
    classifier_ckpt: str = "classifier_esmc600_frozen.pt"
    classifier_output_name: str = "classifier"
    classifier_warmup_fraction: float = 0.05
    classifier_short_length: int = 10
    classifier_epochs: int = 30
    classifier_patience: int = 5
    classifier_reward_scale_floor: float = 0.25

    editor_name: str = "esm3-open"
    adapter_rank: int = 8
    adapter_layers: int = 4
    dapt_enabled: bool = True
    mask_ratio: float = 0.20
    dapt_batch_size: int = 16
    dapt_learning_rate: float = 2e-4
    dapt_epochs: int = 60
    dapt_patience: int = 4

    amino_acids: str = "ACDEFGHIKLMNPQRSTVWY"
    min_length: int = 6
    max_length: int = 50

    positive_file: Path = project_dir / "data/raw/pos_label_clean.csv"

    dapt_source_file: Path = project_dir / "data" / "raw" / "pos_label.csv"

    length_bins: tuple = (
        (6, 10),
        (11, 15),
        (16, 20),
        (21, 25),
        (26, 30),
        (31, 40),
        (41, 50),
    )

    negative_ratio: int = 1
    negative_sampling_threads: int = 8
    negative_candidate_multiplier: int = 4

    classifier_dev_fraction: float = 0.10
    classifier_test_fraction: float = 0.10
    ident_cutoff: float = 0.80
    cov_cutoff: float = 0.80
    rl_root_count: int = 1000
    rl_dev_root_count: int = 100
    rl_min_length: int = 6
    rl_max_length: int = 50

    formal_candidate_count: int = 200
    formal_negative_candidate_count: int = 200
    formal_root_count: int = 100
    positive_roots: int = 100
    root_count: int = 100
    formal_random_min_length: int = 6
    formal_random_max_length: int = 50
    search_seeds: tuple = (42, 43, 44)

    max_steps: int = 8
    max_edit_distance: int = 8
    mutation_decoding: str = "argmax"
    insertion_decoding: str = "argmax"
    policy_operations: tuple = ("MUTATE", "INSERT", "DELETE", "STOP")

    policy_dim: int = 256
    transformer_layers: int = 2
    attention_heads: int = 4

    activity_margin_scale: float = 50.0
    charge_weight: float = 0.15
    hydro_weight: float = 0.10
    structure_weight: float = 0.10

    fold_model: str = "facebook/esmfold_v1"
    fold_device: str = "cuda"
    fold_batch_size: int = 32
    fold_chunk_size: int = 64
    fold_recycles: int = 1
    structure_cache_path: Path = data_dir / "cache" / "structure_scores.sqlite3"
    charge_targets: tuple = (1.0, 3.0, 5.0)

    hydrophobicity_range: tuple = (0.40, 0.60)

    train_epochs: int = 40
    rl_eval_interval: int = 1
    rl_patience: int = 16
    rl_min_delta: float = 0.005
    rl_dev_trajectories: int = 2
    train_learning_rate: float = 1e-4
    policy_ckpt: str = "position_policy.pt"
    batch_size: int = 8
    gradient_accumulation: int = 16
    baseline_decay: float = 0.95
    max_grad_norm: float = 1.0
    operation_hidden_dim: int = 256

    online_trajectories: int = 512
    train_position: bool = True
    online_batch_size: int = 8
    pos_lr: float = 1e-4
    op_lr: float = 3e-4
    online_baseline_decay: float = 0.8
    degradation_penalty: float = 1.0
    degradation_tolerance: float = 0.02
    degradation_floor: float = -0.30
    policy_feature_cache_size: int = 32768
    decoder_logit_cache_size: int = 65536
    frozen_trajectories: int = 80

    top_k: int = 10

    cd_hit_command: tuple = ("cd-hit",)
    cd_hit_word_length: int = 2
    cd_hit_threads: int = 8


cfg = Config()


def seed_everything(seed):
    import random
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
