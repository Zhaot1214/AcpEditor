import math
from collections import OrderedDict
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from config import cfg


class SequenceOutputHeads(nn.Module):

    def __init__(self, heads):
        super().__init__()
        self.sequence_head = heads.sequence_head

    def forward(self, values, embeddings):

        return SimpleNamespace(
            sequence_logits=self.sequence_head(values),
            embeddings=embeddings,
        )


class LoRALinear(nn.Module):

    def __init__(self, base, rank):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        self.scale = 1.0 / rank
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, values):
        update = F.linear(F.linear(values.float(), self.a), self.b)
        return self.base(values) + self.scale * update.to(values.dtype)


def adapter_state(model):

    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if name.endswith(".a") or name.endswith(".b")
    }


class ESM3Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        from esm.models.esm3 import ESM3

        self.backbone = ESM3.from_pretrained(cfg.editor_name, device=torch.device(cfg.device))
        self.backbone.output_heads = SequenceOutputHeads(self.backbone.output_heads)
        dtype = torch.bfloat16 if cfg.precision == "bf16" and "cuda" in cfg.device else torch.float32
        self.backbone.to(dtype=dtype).requires_grad_(False)
        self.tokenizer = self.backbone.tokenizers.sequence
        self.dimension = self.backbone.encoder.sequence_embed.embedding_dim

        for block in self.backbone.transformer.blocks[-cfg.adapter_layers :]:
            for module in list(block.modules()):
                for name, child in list(module.named_children()):
                    if isinstance(child, nn.Linear):
                        setattr(module, name, LoRALinear(child, cfg.adapter_rank))
        self.register_buffer(
            "aa_tokens",
            torch.tensor(
                [self.tokenizer.convert_tokens_to_ids(amino) for amino in cfg.amino_acids], device=cfg.device
            ),
        )

        self.amino_cache = OrderedDict()
        self.amino_requests = self.amino_sequences = self.amino_calls = 0

    def tokenize(self, sequences):

        from esm.utils.encoding import tokenize_sequence

        rows = [tokenize_sequence(sequence, self.tokenizer) for sequence in sequences]
        tokens = pad_sequence(rows, batch_first=True, padding_value=self.tokenizer.pad_token_id)
        return tokens.to(cfg.device)

    def forward(self, tokens):

        sequence_id = tokens.eq(self.tokenizer.pad_token_id).long()
        use_bf16 = cfg.precision == "bf16" and tokens.device.type == "cuda"
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            return self.backbone(sequence_tokens=tokens, sequence_id=sequence_id)

    @torch.no_grad()
    def encode(self, sequences):
        tokens = self.tokenize(sequences)
        embeddings = self(tokens).embeddings.float()
        norm = self.backbone.transformer.norm

        embeddings = F.layer_norm(
            embeddings,
            norm.normalized_shape,
            norm.weight.float(),
            norm.bias.float() if norm.bias is not None else None,
            norm.eps,
        )
        return embeddings

    @torch.no_grad()
    def amino_logits(self, sequences, positions, insertions):

        self.amino_requests += len(sequences)
        keys = list(zip(sequences, positions, insertions))
        values = {}
        for key in keys:
            if key in self.amino_cache:
                values[key] = self.amino_cache[key]
                self.amino_cache.move_to_end(key)
        missing = list(dict.fromkeys(key for key in keys if key not in values))
        for start in range(0, len(missing), cfg.batch_size):
            batch = missing[start : start + cfg.batch_size]
            logits = self._amino_logits(
                [key[0] for key in batch], [key[1] for key in batch], [key[2] for key in batch]
            )
            self.amino_calls += 1
            self.amino_sequences += len(batch)
            for key, row in zip(batch, logits):
                values[key] = row.to(device="cpu", copy=True)

        for key in keys:
            self.amino_cache[key] = values[key]
            self.amino_cache.move_to_end(key)
            while len(self.amino_cache) > cfg.decoder_logit_cache_size:
                self.amino_cache.popitem(last=False)
        return torch.stack([values[key] for key in keys]).to(self.aa_tokens.device)

    @torch.no_grad()
    def _amino_logits(self, sequences, positions, insertions):

        source = self.tokenize(sequences)
        width = source.shape[1] + int(any(insertions))
        tokens = source.new_full((len(sequences), width), self.tokenizer.pad_token_id)
        for row, (sequence, position, insertion) in enumerate(zip(sequences, positions, insertions)):
            site = position + 1
            length = len(sequence) + 2
            if insertion:
                tokens[row, :site] = source[row, :site]
                tokens[row, site + 1 : length + 1] = source[row, site:length]
            else:
                tokens[row, :length] = source[row, :length]
            tokens[row, site] = self.tokenizer.mask_token_id
        logits = self(tokens).sequence_logits
        values = torch.stack(
            [logits[row, position + 1, self.aa_tokens] for row, position in enumerate(positions)]
        ).float()
        for row, (sequence, position, insertion) in enumerate(zip(sequences, positions, insertions)):
            if not insertion:
                values[row, cfg.amino_acids.index(sequence[position])] = -torch.inf

        return values

    @classmethod
    def load(cls):
        encoder = cls()
        if cfg.dapt_enabled:
            state = torch.load(cfg.model_dir / "dapt.pt", map_location="cpu", weights_only=True)
            expected = {
                name for name, _ in encoder.named_parameters() if name.endswith(".a") or name.endswith(".b")
            }
            if set(state) != expected:
                raise ValueError("DAPT weights do not match the current LoRA layers; cannot partially load")
            encoder.load_state_dict(state, strict=False)
        return encoder.eval().requires_grad_(False)
