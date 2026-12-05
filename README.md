# AcpEditor
Editing Anticancer Peptides via Hierarchical Reinforcement Learning and Domain-Adapted Protein Language Models


## Overview
This framework consists of three modules:
* an internal classifier (`ACP/`) built on frozen ESMC-600M representations with Platt calibration to evaluate anticancer activity
* a domain-adapted ESM3 decoder (`dapt/`) fine-tuned with LoRA to propose amino acid substitutions and insertions
* a hierarchical reinforcement learning policy (`rl/`, `edit/`) that chooses an edit operation (`MUTATE`, `INSERT`, `DELETE`, or `STOP`) and target site to optimize peptide sequences


The figure below illustrates an insertion step in AcpEditor. The policy selects the edit and its position, and the adapted ESM3 proposes the residue. The reward combines predicted anticancer activity, net charge, hydrophobicity, and predicted secondary structure to guide subsequent edits.

![AcpEditor workflow showing edit selection, ESM3 residue prediction, and reward feedback](acpeditor-workflow.png)

## Requirements
* Python >= 3.12 (tested on Linux with Python 3.12.3, PyTorch 2.8.0, CUDA 12.8)
* Install dependencies:
```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```
* Cache the following Hugging Face models locally before running (offline mode is enabled in `config.py`; set `HF_HOME` if stored outside the default cache):
  * `EvolutionaryScale/esmc-600m-2024-12` (rev `e4d83bc7e10fd55c92e598e545f4a76bf044a6e5c`)
  * `EvolutionaryScale/esm3-sm-open-v1` (rev `47f0545b2b6daf26a93439a3cd610f4f7f3d55478`)
  * `facebook/esmfold_v1` (rev `75a3841ee059df2bf4d56688166c8fb459ddd97a`)


## Data and Checkpoints
* Processed splits and archived formal root sets (`positive`, `negative`, `random`) are provided under `data/processed/`.
* Trained checkpoints (`classifier_esmc600_frozen.pt`, `dapt.pt`, `position_policy.pt`) are provided under `models/`.
* Rebuilding splits from raw data (`pos_label.csv`, `pos_label_clean.csv`, `APD_Hs_all.fasta`, `acp240.txt`, `acp740.txt` in `data/raw/`) requires `cd-hit` on `PATH`:
```bash
python run.py data  # overwrites data/processed/ and clears archived formal root manifests
```


## Usage

### 1) Internal ACP classifier
(Optional if using `./models/classifier_esmc600_frozen.pt` directly)
```bash
python run.py classifier
python run.py classifier-evaluate
```

### 2) Fine-tune ESM3 with DAPT
(Optional if using `./models/dapt.pt` directly)
```bash
python run.py dapt
```

### 3) AcpEditor framework

#### Stage 1: Train position policy
(Optional if using `./models/position_policy.pt` directly)
```bash
python run.py rl
```

#### Stages 2 & 3: Adapt per-root policy and generate candidates
Default parameters in `config.py`: `max_steps = 8`, `max_edit_distance = 8`, `online_trajectories = 512`, `frozen_trajectories = 80`, `top_k = 10` (sequence length 6-50).
```bash
python run.py edit --phase train --groups positive negative random
python run.py edit --phase generate --groups positive negative random
python run.py terminal-report --properties
```
`terminal-report` ranks distinct terminal sequences per root and seed by internal activity and writes the top 10 candidates to `outputs/terminal_top10.csv`.
