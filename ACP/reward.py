import ast
import json
import logging
import sqlite3
from time import perf_counter

import numpy as np
import torch

from ACP.model import ACPClassifier
from config import cfg

KD_HYDROPATHY = {
    "A": 1.8,
    "C": 2.5,
    "D": -3.5,
    "E": -3.5,
    "F": 2.8,
    "G": -0.4,
    "H": -3.2,
    "I": 4.5,
    "K": -3.9,
    "L": 3.8,
    "M": 1.9,
    "N": -3.5,
    "P": -1.6,
    "Q": -3.5,
    "R": -4.5,
    "S": -0.8,
    "T": -0.7,
    "V": 4.2,
    "W": -0.9,
    "Y": -1.3,
}


class _KnownFoldContactWarning(logging.Filter):

    def filter(self, record):
        message = record.getMessage()
        prefix = "Some weights of EsmForProteinFolding were not initialized from the model checkpoint at "
        marker = " and are newly initialized: "
        if not message.startswith(prefix) or marker not in message:
            return True
        checkpoint, _, rest = message[len(prefix) :].partition(marker)
        if checkpoint != "facebook/esmfold_v1":
            return True
        try:
            keys = ast.literal_eval(rest.split("\n", 1)[0])
        except (ValueError, SyntaxError):
            return True
        return not (
            isinstance(keys, list)
            and set(keys) == {"esm.contact_head.regression.bias", "esm.contact_head.regression.weight"}
        )


def net_charge(sequence):
    """Henderson–Hasselbalch net charge at pH 7 with free termini."""
    positive_pka = {"K": 10.67, "R": 12.10, "H": 6.04}
    negative_pka = {"D": 3.71, "E": 4.15, "C": 8.14, "Y": 10.10}
    positive = 1.0 / (1.0 + 10.0 ** (7.0 - 9.38))
    negative = 1.0 / (1.0 + 10.0 ** (2.15 - 7.0))
    positive += sum(
        sequence.count(amino) / (1.0 + 10.0 ** (7.0 - pka)) for amino, pka in positive_pka.items()
    )
    negative += sum(
        sequence.count(amino) / (1.0 + 10.0 ** (pka - 7.0)) for amino, pka in negative_pka.items()
    )
    return round(positive - negative, 3)


def hydrophobic_fraction(sequence):

    return sum(amino in "ACFILMV" for amino in sequence) / len(sequence)


def kd_gravy(sequence):

    return sum(KD_HYDROPATHY[amino] for amino in sequence) / len(sequence)


def interval_score(value, bounds):

    low, high = bounds
    deviation = max(low - value, value - high, 0.0)
    return max(0.0, 1.0 - deviation / (high - low))


def charge_score(value, root_length):
    """Divide net charge by the target for the original root length and cap at 1.

    Default targets are 1, 3, and 5 for lengths up to 10, 11 to 15, and above 15.
    """

    if root_length <= 10:
        target = cfg.charge_targets[0]
    elif root_length <= 15:
        target = cfg.charge_targets[1]
    else:
        target = cfg.charge_targets[2]
    return min(value / target, 1.0)


def property_scores(sequence, root_length):

    return (
        charge_score(net_charge(sequence), root_length),
        interval_score(hydrophobic_fraction(sequence), cfg.hydrophobicity_range),
    )


def structure_components(backbone, confidence):

    import pydssp

    labels = np.asarray(pydssp.assign(backbone, out_type="c3"))
    confidence = np.asarray(confidence)
    helix_score = float(confidence[labels == "H"].sum() / (100 * len(labels)))
    beta_score = float(confidence[labels == "E"].sum() / (100 * len(labels)))
    return {
        "structure": helix_score + beta_score,
        "helix_score": helix_score,
        "beta_score": beta_score,
        "mean_plddt": float(confidence.mean()),
    }


class StructureScorer:
    def __init__(self):
        self.model = None
        self.cache = {}
        self.disk = None
        self.disk_cache_hits = 0
        self.model_calls = self.sequence_count = self.requests = 0
        self.seconds = 0.0

    def open_cache(self):
        """Reuse structure scores for sequences evaluated with the same fold settings."""
        # Cached scores depend on the folding model and recycle count.
        self.namespace = json.dumps({"model": cfg.fold_model, "recycles": cfg.fold_recycles}, sort_keys=True)
        cfg.structure_cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.disk = sqlite3.connect(cfg.structure_cache_path)
        self.disk.execute("PRAGMA journal_mode=WAL")
        self.disk.execute("""CREATE TABLE IF NOT EXISTS scores (
            namespace TEXT, sequence TEXT, structure REAL, helix_score REAL, beta_score REAL,
            mean_plddt REAL, PRIMARY KEY (namespace, sequence)) WITHOUT ROWID""")
        self.disk.commit()
        print(
            f"[STRUCTURE CACHE] path={cfg.structure_cache_path} | namespace={self.namespace[:12]}", flush=True
        )

    @torch.random.fork_rng(devices=[])
    def load_model(self):

        from transformers import AutoTokenizer, EsmForProteinFolding

        self.tokenizer = AutoTokenizer.from_pretrained(cfg.fold_model, local_files_only=True)
        logger = logging.getLogger("transformers.modeling_utils")
        known_warning = _KnownFoldContactWarning()
        logger.addFilter(known_warning)
        try:
            model = (
                EsmForProteinFolding.from_pretrained(
                    cfg.fold_model,
                    local_files_only=True,
                    use_safetensors=False,
                )
                .eval()
                .requires_grad_(False)
            )
        finally:
            logger.removeFilter(known_warning)
        if "cuda" in cfg.fold_device:

            model.esm.half()
        self.model = model.to(cfg.fold_device)
        self.model.trunk.set_chunk_size(cfg.fold_chunk_size)

    @torch.no_grad()
    def assess(self, sequences):
        started = perf_counter()
        self.requests += len(sequences)
        missing = list(dict.fromkeys(sequence for sequence in sequences if sequence not in self.cache))
        if missing and self.disk is None:
            self.open_cache()
        for start in range(0, len(missing), 500):
            batch = missing[start : start + 500]
            placeholders = ",".join("?" for _ in batch)
            rows = self.disk.execute(
                f"SELECT sequence, structure, helix_score, beta_score, mean_plddt FROM scores "
                f"WHERE namespace=? AND sequence IN ({placeholders})",
                [self.namespace, *batch],
            ).fetchall()
            for sequence, structure, helix, beta, confidence in rows:
                self.cache[sequence] = {
                    "structure": structure,
                    "helix_score": helix,
                    "beta_score": beta,
                    "mean_plddt": confidence,
                }
            self.disk_cache_hits += len(rows)
        missing = [sequence for sequence in missing if sequence not in self.cache]
        if missing and self.model is None:
            self.load_model()
        missing.sort(key=len)
        for start in range(0, len(missing), cfg.fold_batch_size):
            batch = missing[start : start + cfg.fold_batch_size]
            inputs = self.tokenizer(
                batch, return_tensors="pt", add_special_tokens=False,
                padding=True, return_attention_mask=True,
            )
            inputs = {name: value.to(cfg.fold_device) for name, value in inputs.items()}
            output = self.model(**inputs, num_recycles=cfg.fold_recycles)
            self.model_calls += 1
            self.sequence_count += len(batch)
            coordinates = output.positions[-1, :, :, :4].float().cpu().numpy()
            confidence = output.plddt[:, :, 1].float().cpu().numpy()
            del output
            saved = []
            for sequence, backbone, scores in zip(batch, coordinates, confidence):
                length = len(sequence)
                backbone, scores = backbone[:length], scores[:length]
                if scores.max() <= 1:
                    scores = scores * 100
                metrics = structure_components(backbone, scores)
                if not all(np.isfinite(value) for value in metrics.values()):
                    raise FloatingPointError("non-finite structure score; cannot write to cache")
                self.cache[sequence] = metrics
                saved.append(
                    (
                        self.namespace,
                        sequence,
                        metrics["structure"],
                        metrics["helix_score"],
                        metrics["beta_score"],
                        metrics["mean_plddt"],
                    )
                )

            with self.disk:
                self.disk.executemany("INSERT OR IGNORE INTO scores VALUES (?, ?, ?, ?, ?, ?)", saved)
        self.seconds += perf_counter() - started
        return [self.cache[sequence] for sequence in sequences]


class Reward:
    def __init__(self):
        self.classifier = ACPClassifier.load()
        self.structure = StructureScorer()
        self.activity_cache = {}
        self.energy_cache = {}
        self.activity_requests = self.classifier_calls = self.classifier_sequences = 0
        self.classifier_seconds = 0.0

    def costs(self):
        return {
            "activity_requests": self.activity_requests,
            "classifier_calls": self.classifier_calls,
            "classifier_sequences": self.classifier_sequences,
            "classifier_seconds": self.classifier_seconds,
            "activity_cache_hits": self.activity_requests - self.classifier_sequences,
            "fold_requests": self.structure.requests,
            "fold_model_calls": self.structure.model_calls,
            "fold_sequences": self.structure.sequence_count,
            "fold_seconds": self.structure.seconds,
            "fold_disk_cache_hits": self.structure.disk_cache_hits,
        }

    def _score(self, sequences):
        self.activity_requests += len(sequences)
        missing = list(
            dict.fromkeys(sequence for sequence in sequences if sequence not in self.activity_cache)
        )
        if missing:
            started = perf_counter()
            probabilities, energies = self.classifier.predict_scores(missing)
            self.classifier_seconds += perf_counter() - started
            self.classifier_calls += (
                len(missing) + cfg.encoder_batch - 1
            ) // cfg.encoder_batch
            self.classifier_sequences += len(missing)
            self.activity_cache.update(zip(missing, probabilities))
            self.energy_cache.update(zip(missing, energies))

    def activity(self, sequences):

        self._score(sequences)
        return [self.activity_cache[sequence] for sequence in sequences]

    def energy(self, sequences):

        self._score(sequences)
        return [self.energy_cache[sequence] for sequence in sequences]

    def activity_score(self, sequences):
        """Activity uses the logit margin: probabilities saturate above 0.99, the margin does not; dividing by scale is a unit conversion."""

        temperature = self.classifier.temperature
        return [energy * temperature / cfg.activity_margin_scale for energy in self.energy(sequences)]

    def fast(self, sequences, roots):
        """Each state uses its own root length; shared sequences across trajectories never mix charge references."""
        if len(sequences) != len(roots):
            raise ValueError("Fast scores require one root per sequence")
        values = []
        for sequence, root, activity in zip(sequences, roots, self.activity_score(sequences)):
            charge, hydro = property_scores(sequence, len(root))
            values.append(activity + cfg.charge_weight * charge + cfg.hydro_weight * hydro)
        return values

    def utility(self, sequences, roots):

        fast = self.fast(sequences, roots)
        if cfg.structure_weight == 0:
            return fast
        return [
            value + cfg.structure_weight * metrics["structure"]
            for value, metrics in zip(fast, self.structure.assess(sequences))
        ]

    def terminal(self, roots, sequences):

        return [
            row["activity_gain"]
            + row["charge_return"]
            + row["hydrophobicity_return"]
            + row["structure_return"]
            for row in self.reward_terms(roots, sequences)
        ]

    def reward_terms(self, roots, sequences, include_structure=True):
        """Return root-relative activity, charge, hydrophobicity, and structure gains."""
        if len(roots) != len(sequences):
            raise ValueError("Activity returns require one final sequence per root")

        count = len(roots)
        combined = list(roots) + list(sequences)
        energies = self.energy(combined)
        activities = self.activity(combined)
        scores = self.activity_score(combined)
        if include_structure and cfg.structure_weight:
            structures = [row["structure"] for row in self.structure.assess(combined)]
        else:
            structures = [0.0] * len(combined)
        components = []
        for root, sequence, root_a, final_a, root_s_score, final_s_score, root_e, final_e, root_s, final_s in zip(
            roots,
            sequences,
            activities[:count],
            activities[count:],
            scores[:count],
            scores[count:],
            energies[:count],
            energies[count:],
            structures[:count],
            structures[count:],
        ):
            root_charge, root_hydro = property_scores(root, len(root))
            final_charge, final_hydro = property_scores(sequence, len(root))
            components.append(
                {
                    "activity_gain": final_s_score - root_s_score,
                    "activity_probability_gain": final_a - root_a,
                    "activity_logit_gain": final_e - root_e,
                    "charge_return": cfg.charge_weight * (final_charge - root_charge),
                    "hydrophobicity_return": cfg.hydro_weight * (final_hydro - root_hydro),
                    "structure_return": cfg.structure_weight * (final_s - root_s),
                }
            )
        return components
