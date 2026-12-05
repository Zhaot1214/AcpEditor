import pandas as pd
import torch
from time import perf_counter
from torch.nn import functional as F

from config import cfg, seed_everything
from dapt.encoder import ESM3Encoder, adapter_state


def masked_batch(encoder, sequences, generator=None):

    tokens = encoder.tokenize(sequences)
    labels = torch.full_like(tokens, -100)
    for row, sequence in enumerate(sequences):
        count = max(1, round(len(sequence) * cfg.mask_ratio))
        positions = torch.randperm(len(sequence), device=tokens.device, generator=generator)[:count] + 1
        labels[row, positions] = tokens[row, positions]
        tokens[row, positions] = encoder.tokenizer.mask_token_id
    return tokens, labels


def run_epoch(encoder, sequences, optimizer=None):

    training = optimizer is not None
    encoder.train(training)
    order = torch.randperm(len(sequences)).tolist() if training else range(len(sequences))

    generator = None if training else torch.Generator(device=cfg.device).manual_seed(cfg.seed + 1)
    total_loss, total_tokens = 0.0, 0
    with torch.set_grad_enabled(training):
        for start in range(0, len(order), cfg.dapt_batch_size):
            batch = [sequences[index] for index in order[start : start + cfg.dapt_batch_size]]
            tokens, labels = masked_batch(encoder, batch, generator)
            logits = encoder(tokens).sequence_logits.float()
            loss = F.cross_entropy(
                logits.flatten(0, 1), labels.flatten(), reduction="mean" if training else "sum"
            )
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 1.0)
                optimizer.step()
            count = int((labels != -100).sum())
            total_loss += loss.item() * (count if training else 1)
            total_tokens += count
    return total_loss / total_tokens


def train():
    seed_everything(cfg.seed)
    cfg.model_dir.mkdir(parents=True, exist_ok=True)
    output_dir = cfg.output_dir / "dapt"
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = cfg.data_dir / "processed"
    sequences = pd.read_csv(data_dir / "editor_fit.csv").sequence.tolist()
    dev_sequences = pd.read_csv(data_dir / "editor_dev.csv").sequence.tolist()
    print(f"[DAPT] train={len(sequences)} | dev={len(dev_sequences)}", flush=True)
    encoder = ESM3Encoder()
    parameters = [parameter for parameter in encoder.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=cfg.dapt_learning_rate, weight_decay=1e-2)
    best_loss, stale, history = float("inf"), 0, []

    for epoch in range(cfg.dapt_epochs):
        started = perf_counter()
        train_loss = run_epoch(encoder, sequences, optimizer)
        dev_loss = run_epoch(encoder, dev_sequences)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "dev_loss": dev_loss})
        print(
            f"[DAPT] {epoch + 1:02d}/{cfg.dapt_epochs} "
            f"| train_loss={history[-1]['train_loss']:.4f} | dev_loss={dev_loss:.4f} "
            f"| time={perf_counter() - started:.1f}s",
            flush=True,
        )
        if dev_loss < best_loss:
            best_loss, stale = dev_loss, 0
            torch.save(adapter_state(encoder), cfg.model_dir / "dapt.pt")
        else:
            stale += 1
            if stale >= cfg.dapt_patience:
                print(f"[DAPT] early stop | best_dev_loss={best_loss:.4f}", flush=True)
                break
    pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)


if __name__ == "__main__":
    train()