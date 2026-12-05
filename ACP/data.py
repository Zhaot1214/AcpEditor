import json
import zlib
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ACP.grouping import cd_hit_groups
from ACP.homology import HomologyIndex, merge_positive_groups
from config import cfg

SPLITS = ("train", "dev", "test")


def _addition_delta(allocated, targets, feature, weights):

    return ((2 * (allocated - targets) * feature + feature**2) * weights).sum(axis=1)


def split_positives(sequences, groups, sources):
    fractions = np.array(
        [
            1 - cfg.classifier_dev_fraction - cfg.classifier_test_fraction,
            cfg.classifier_dev_fraction,
            cfg.classifier_test_fraction,
        ]
    )
    if (fractions <= 0).any():
        raise ValueError("Train/dev/test fractions must be positive")
    sizes = np.array([len(members) for members in groups])
    lengths = pd.get_dummies(pd.Series(list(map(len, sequences)))).to_numpy(dtype=float)

    tokens = [
        sorted({token.strip().casefold() for token in str(source).split(";") if token.strip()}) or ["unknown"]
        for source in sources
    ]
    source_names = sorted({token for row in tokens for token in row})
    source_index = {name: i for i, name in enumerate(source_names)}
    provenance = np.zeros((len(sequences), len(source_names)))
    for row, names in enumerate(tokens):
        for name in names:
            provenance[row, source_index[name]] = 1 / len(names)

    group_lengths = np.array([lengths[members].sum(axis=0) for members in groups])
    group_sources = np.array([provenance[members].sum(axis=0) for members in groups])

    size_classes = np.eye(5)[np.digitize(sizes, [2, 6, 21, 101])] * sizes[:, None]
    blocks = (sizes[:, None], group_lengths, group_sources, size_classes)
    features = np.concatenate(blocks, axis=1)
    targets = fractions[:, None] * features.sum(axis=0)

    weights = np.concatenate(
        [np.full(block.shape[1], weight / block.shape[1]) for block, weight in zip(blocks, (4, 1, 1, 1))]
    )
    weights = weights / np.maximum(targets, 1)
    rng = np.random.default_rng(cfg.seed)
    assignments = np.full(len(groups), -1, dtype=int)
    allocated = np.zeros_like(targets)
    for i in rng.permutation(len(groups)):
        delta = _addition_delta(allocated, targets, features[i], weights)
        split = int(np.argmin(delta))
        assignments[i] = split
        allocated[split] += features[i]

    minimums = np.array([1, 1, cfg.formal_candidate_count])
    for _ in range(20):
        moved = False
        for i in rng.permutation(len(groups)):
            current = assignments[i]
            if allocated[current, 0] - sizes[i] < minimums[current]:
                continue
            removal = (
                (-2 * (allocated[current] - targets[current]) * features[i] + features[i] ** 2)
                * weights[current]
            ).sum()
            delta = removal + _addition_delta(allocated, targets, features[i], weights)
            delta[current] = 0
            split = int(np.argmin(delta))
            if delta[split] < -1e-9:
                allocated[current] -= features[i]
                allocated[split] += features[i]
                assignments[i] = split
                moved = True
        if not moved:
            break
    filled = allocated[:, 0]
    if (filled[1:] == 0).any() or filled[0] <= 0:
        raise ValueError("Whole positive groups cannot populate all three splits")
    if filled[2] < cfg.formal_candidate_count:
        raise ValueError("Test positives cannot cover the formal root count")
    frame = pd.DataFrame(
        {
            "sample_id": [f"positive_{i + 1:06d}" for i in range(len(sequences))],
            "sequence": sequences,
            "label": 1,
        }
    )
    for i, members in enumerate(groups):
        frame.loc[members, "cluster_id"] = f"positive_group_{i + 1:06d}"
        frame.loc[members, "cluster_size"] = len(members)
        frame.loc[members, "split"] = SPLITS[assignments[i]]
    frame["cluster_size"] = frame.cluster_size.astype(int)
    return frame


def clean_sequences(sequences):

    amino_acids = set(cfg.amino_acids)
    seen = set()
    cleaned = []
    for sequence in sequences:
        if not isinstance(sequence, str):
            continue
        sequence = "".join(sequence.split()).upper()
        if not cfg.min_length <= len(sequence) <= cfg.max_length:
            continue
        if not set(sequence).issubset(amino_acids):
            continue
        if sequence not in seen:
            seen.add(sequence)
            cleaned.append(sequence)
    return cleaned


def read_fasta(path, label=None):

    sequence_parts = []
    keep_record = False
    with path.open(encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line.startswith(">"):

                if sequence_parts and keep_record:
                    yield "".join(sequence_parts)
                keep_record = label is None or line.rsplit("|", 1)[-1] == str(label)
                sequence_parts = []
            elif line:
                sequence_parts.append(line)

        if sequence_parts and keep_record:
            yield "".join(sequence_parts)


def length_groups(sequences):

    return [[seq for seq in sequences if low <= len(seq) <= high] for low, high in cfg.length_bins]


def sample_by_length(sequences, count, seed):

    if count == 0:
        return []
    if len(sequences) < count:
        raise ValueError(f"Need {count} sequences, but only {len(sequences)} are available")
    rng = np.random.default_rng(seed)
    groups = length_groups(sequences)
    sizes = np.array([len(group) for group in groups])

    expected = count * sizes / sizes.sum()
    allocations = np.floor(expected).astype(int)

    remaining = int(count - allocations.sum())
    order = np.argsort(-(expected - allocations), kind="stable")
    allocations[order[:remaining]] += 1
    selected = []
    for group, allocation in zip(groups, allocations):

        indices = rng.choice(len(group), size=int(allocation), replace=False)
        selected.extend(group[index] for index in indices)
    rng.shuffle(selected)
    return selected


def without(sequences, excluded):

    excluded = set(excluded)
    return [seq for seq in sequences if seq not in excluded]


def generate_random_roots(forbidden, count, seed, min_length, max_length):

    rng = np.random.default_rng(seed)
    alphabet = list(cfg.amino_acids)
    seen, sequences = set(forbidden), []
    while len(sequences) < count:

        length = int(rng.integers(min_length, max_length + 1))

        sequence = "".join(rng.choice(alphabet, size=length).tolist())
        if sequence not in seen:
            seen.add(sequence)
            sequences.append(sequence)
    return sequences


def _unique_roots(count, seed, excluded, references, **generation_options):

    sequences, pool = [], set(excluded)
    while len(sequences) < count:
        batch = generate_random_roots(pool, count - len(sequences), seed, **generation_options)
        seed += 1
        for sequence in batch:
            pool.add(sequence)
            if next(references.matches(sequence), None) is None:
                sequences.append(sequence)
    return sequences


def random_position_roots():
    """Generate train and dev roots isolated from classifier and formal sequences."""
    directory = cfg.data_dir / "processed"
    references = []
    for name in (
        "classifier_train.csv",
        "classifier_dev.csv",
        "classifier_test.csv",
        "formal_positive_candidates.csv",
        "formal_negative_candidates.csv",
        "formal_random_roots.csv",
    ):
        references.extend(pd.read_csv(directory / name).sequence.tolist())
    index = HomologyIndex(references)
    excluded = set(references)
    parts = {}
    for split, count, seed in (
        ("train", cfg.rl_root_count, cfg.seed + 30),
        ("dev", cfg.rl_dev_root_count, cfg.seed + 40),
    ):
        sequences = stratified_random_roots(count, seed, excluded, index)
        parts[split] = pd.DataFrame({"sequence": sequences})
        excluded.update(sequences)
        index = HomologyIndex(index.sequences + sequences)
    return parts


def stratified_random_roots(count, seed, excluded, references):

    lengths = [
        (max(low, cfg.rl_min_length), min(high, cfg.rl_max_length))
        for low, high in cfg.length_bins
        if high >= cfg.rl_min_length and low <= cfg.rl_max_length
    ]
    widths = np.array([high - low + 1 for low, high in lengths])
    expected = count * widths / widths.sum()
    quotas = np.floor(expected).astype(int)
    quotas[np.argsort(-(expected - quotas), kind="stable")[: int(count - quotas.sum())]] += 1
    sequences, forbidden = [], set(excluded)
    for i, ((low, high), quota) in enumerate(zip(lengths, quotas)):
        generated = _unique_roots(
            int(quota), seed + i, forbidden, references, min_length=low, max_length=high
        )
        sequences.extend(generated)
        forbidden.update(generated)
    rng = np.random.default_rng(seed)
    rng.shuffle(sequences)
    return sequences


def residue_composition(sequences, batch_size=16384):

    width = len(cfg.amino_acids)
    lookup = np.full(256, -1, dtype=np.int16)
    lookup[np.frombuffer(cfg.amino_acids.encode("ascii"), dtype=np.uint8)] = np.arange(width)
    frequencies = np.empty((len(sequences), width), dtype=np.float64)
    for start in range(0, len(sequences), batch_size):
        batch = sequences[start : start + batch_size]
        lengths = np.fromiter(map(len, batch), dtype=np.int64, count=len(batch))
        if (lengths == 0).any():
            raise ValueError("Cannot compute residue composition for empty sequences")
        residues = lookup[np.frombuffer("".join(batch).encode("ascii"), dtype=np.uint8)]
        if (residues < 0).any():
            raise ValueError("Residue composition requires standard amino acids")
        rows = np.repeat(np.arange(len(batch)), lengths)
        counts = np.bincount(rows * width + residues, minlength=len(batch) * width)
        frequencies[start : start + len(batch)] = counts.reshape(-1, width) / lengths[:, None]
    return frequencies


def groups_from_cluster_file(sequences, frame, column):

    if frame[column].isna().any():
        raise ValueError(f"Positive input contains missing {column}")
    keys = frame.sequence.astype(str).str.replace(r"\s+", "", regex=True).str.upper()
    mapping = dict(zip(keys, frame[column].astype(str)))
    missing = [sequence for sequence in sequences if sequence not in mapping]
    if missing:
        raise ValueError(f"{column} missing grouping for {len(missing)} positives, e.g. {missing[0]}")
    buckets = {}
    for index, sequence in enumerate(sequences):
        buckets.setdefault(mapping[sequence], []).append(index)
    groups = list(buckets.values())
    return groups, [members[0] for members in groups]


def reserved_sequences(raw, positives):

    reserved = list(positives)
    reserved += clean_sequences(pd.read_csv(raw / "pos_label.csv").Sequence)
    return list(dict.fromkeys(reserved))


def load_raw_data():
    raw = cfg.data_dir / "raw"

    path = cfg.positive_file
    source = pd.read_csv(path)
    if "sequence" in source.columns:
        source = source.rename(
            columns={"sequence": "Sequence", "sample_id": "Peptides", "original_source": "Database"}
        )
    print(f"[DATA] positive source: {path}", flush=True)
    source["sequence"] = source.Sequence.map(
        lambda value: "".join(value.split()).upper() if isinstance(value, str) else ""
    )
    positives = clean_sequences(source.sequence)
    metadata = (
        source.loc[source.sequence.isin(positives)]
        .groupby("sequence")[["Peptides", "Database"]]
        .agg(lambda values: ";".join(sorted(set(values.dropna().astype(str)))))
        .rename(columns={"Peptides": "source_id", "Database": "source"})
    )

    reserved = reserved_sequences(raw, positives)
    background = without(clean_sequences(read_fasta(raw / "APD_Hs_all.fasta")), reserved)
    benchmark = without(
        clean_sequences(
            sequence for name in ("acp740.txt", "acp240.txt") for sequence in read_fasta(raw / name, label=0)
        ),
        reserved,
    )
    return positives, background, benchmark, metadata


def match_negatives(positives, pool, formal_roots):

    protected = positives.sequence.tolist() + [
        sequence for group in formal_roots.values() for sequence in group
    ]
    previous, selected, records = [], [], []
    used, rejected = set(), set()
    rng = np.random.default_rng(cfg.seed + 200)
    pool_lengths = pool.sequence.str.len().to_numpy()
    positive_lengths = positives.sequence.str.len().to_numpy()
    pool["split"] = ""

    for low, high in cfg.length_bins:
        members = rng.permutation(np.flatnonzero((pool_lengths >= low) & (pool_lengths <= high)))
        counts = np.array(
            [
                int(((positive_lengths >= low) & (positive_lengths <= high) & positives.split.eq(name)).sum())
                for name in SPLITS
            ]
        )
        if not counts.sum():
            continue
        quotas = np.floor(len(members) * counts / counts.sum()).astype(int)
        quotas[np.argmax(counts)] += len(members) - quotas.sum()
        start = 0
        for name, count in zip(SPLITS, quotas):
            pool.loc[members[start : start + count], "split"] = name
            start += count
    for name in SPLITS:
        references = HomologyIndex(protected + previous)
        part = positives.loc[positives.split.eq(name)]
        accepted = []
        last_log = perf_counter()
        print(f"[DATA] {name} | matching negatives={len(part) * cfg.negative_ratio}", flush=True)
        for low, high in cfg.length_bins:
            anchors = part.loc[part.sequence.str.len().between(low, high)].sample(
                frac=1, random_state=cfg.seed
            )
            if anchors.empty:
                continue
            candidates = pool.loc[pool.split.eq(name) & pool.sequence.str.len().between(low, high)]
            if len(candidates) < len(anchors) * cfg.negative_ratio:
                raise ValueError(f"{name}: insufficient background representatives for {low}-{high} aa")
            ids = candidates.index.to_numpy()
            sequences = candidates.sequence.tolist()
            features = np.sqrt(residue_composition(sequences))
            tree = cKDTree(features)
            points = np.sqrt(residue_composition(anchors.sequence.tolist()))
            for anchor, point in zip(anchors.itertuples(), points):
                needed = cfg.negative_ratio
                k = min(len(ids), max(32, cfg.negative_ratio * cfg.negative_candidate_multiplier))
                while needed:
                    distances, neighbors = tree.query(point, k=k, workers=cfg.negative_sampling_threads)
                    distances, neighbors = np.atleast_1d(distances), np.atleast_1d(neighbors)
                    for offset in np.lexsort((neighbors, distances)):
                        local = int(neighbors[offset])
                        candidate_id = int(ids[local])
                        if candidate_id in used or candidate_id in rejected:
                            continue
                        sequence = sequences[local]
                        conflict = next(references.matches(sequence), None)
                        keep = conflict is None
                        records.append(
                            {
                                "positive_sequence": anchor.sequence,
                                "positive_sample_id": anchor.sample_id,
                                "positive_cluster_id": anchor.cluster_id,
                                "positive_split": name,
                                "negative_sequence": sequence,
                                "negative_sample_id": pool.at[candidate_id, "sample_id"],
                                "negative_cluster_id": pool.at[candidate_id, "cluster_id"],
                                "split": name,
                                "length_bin": f"{low}-{high}",
                                "composition_distance": float(distances[offset] / np.sqrt(2)),
                                "retained_in_classifier": keep,
                                "filter_reason": "" if keep else "homology_conflict",
                                "conflict_sequence": "" if keep else references.sequences[conflict],
                            }
                        )
                        if not keep:
                            rejected.add(candidate_id)
                            continue
                        used.add(candidate_id)
                        accepted.append(candidate_id)
                        needed -= 1
                        if not needed:
                            break
                    if needed:
                        if k == len(ids):
                            raise ValueError(f"{name}: background exhausted for positive {anchor.sample_id}")
                        k = min(len(ids), k * 2)
                if perf_counter() - last_log >= 30:
                    print(
                        f"[DATA] {name} | matched={len(accepted)}/{len(part) * cfg.negative_ratio}",
                        flush=True,
                    )
                    last_log = perf_counter()
            del tree, features
        chosen = pool.loc[accepted].copy()
        selected.append(chosen)
        previous.extend(chosen.sequence)
        print(
            f"[DATA] {name} | positive={len(part)} | negative={len(chosen)} | ratio={cfg.negative_ratio}:1",
            flush=True,
        )
    negatives = pd.concat(selected, ignore_index=True)
    negatives["label"] = 0
    negatives["source"] = "APD_Hs_all"
    negatives["source_id"] = ""
    negatives["is_representative"] = True
    negatives["cluster_type"] = "negative"
    return negatives, pd.DataFrame(records)


def editor_corpus(excluded):
    """DAPT corpus from the raw positive table, minus dev/test positives and formal roots, split 9:1 by CRC32."""

    raw = pd.read_csv(cfg.dapt_source_file)
    column = "Sequence" if "Sequence" in raw.columns else "sequence"
    pool = [sequence for sequence in clean_sequences(raw[column]) if sequence not in excluded]
    fit = [sequence for sequence in pool if zlib.crc32(sequence.encode()) % 10 != 0]
    dev = [sequence for sequence in pool if zlib.crc32(sequence.encode()) % 10 == 0]
    return fit, dev


def build():
    print("[DATA] 1/5 | loading raw sequences", flush=True)
    positives, background, benchmark, metadata = load_raw_data()
    forbidden = set(positives) | set(background) | set(benchmark)
    index = HomologyIndex(positives)

    reserved = set(benchmark)
    benchmark = [sequence for sequence in benchmark if next(index.matches(sequence), None) is None]
    random_roots = _unique_roots(
        cfg.formal_root_count,
        cfg.seed + 3,
        forbidden,
        index,
        min_length=cfg.formal_random_min_length,
        max_length=cfg.formal_random_max_length,
    )

    random_index = HomologyIndex(random_roots)
    benchmark = [seq for seq in benchmark if next(random_index.matches(seq), None) is None]
    formal_roots = {
        "negative": sample_by_length(benchmark, cfg.formal_negative_candidate_count, cfg.seed + 1),
        "random": random_roots,
    }

    print("[DATA] 2/5 | positive CD-HIT and complete cross-cluster links", flush=True)
    cluster_frame = pd.read_csv(cfg.positive_file)
    column = next((name for name in ("original_cluster_id", "cluster_id") if name in cluster_frame), None)
    if column is not None:

        groups, representatives = groups_from_cluster_file(positives, cluster_frame, column)
        print(f"[DATA] reuse clusters: {cfg.positive_file.name} | " f"clusters={len(groups)}", flush=True)
    else:
        groups, representatives = cd_hit_groups(positives)
        groups = merge_positive_groups(positives, groups)
    positive_frame = split_positives(positives, groups, metadata.loc[positives, "source"]).join(
        metadata, on="sequence"
    )
    positive_frame["cluster_type"] = "positive"
    positive_frame["is_representative"] = positive_frame.sequence.isin(
        {positives[i] for i in representatives}
    )
    formal_roots["positive"] = sample_by_length(
        positive_frame.loc[positive_frame.split.eq("test"), "sequence"].tolist(),
        cfg.formal_candidate_count,
        cfg.seed,
    )
    counts = positive_frame.split.value_counts()
    print(
        f"[DATA] positive groups={len(groups)} | " + " | ".join(f"{name}={counts[name]}" for name in SPLITS),
        flush=True,
    )

    print("[DATA] 3/5 | background CD-HIT representatives", flush=True)
    groups, representatives = cd_hit_groups(background)
    pool = pd.DataFrame(
        {
            "sample_id": [f"negative_{i + 1:07d}" for i in range(len(groups))],
            "sequence": [background[i] for i in representatives],
            "cluster_id": [f"negative_cluster_{i + 1:07d}" for i in range(len(groups))],
            "cluster_size": list(map(len, groups)),
        }
    )

    pool = pool.loc[~pool.sequence.isin(reserved)].reset_index(drop=True)
    del background, groups, representatives
    print("[DATA] 4/5 | isolated hard-negative matching", flush=True)
    negatives, matches = match_negatives(positive_frame, pool, formal_roots)
    frame = pd.concat([positive_frame, negatives], ignore_index=True)
    frames = {
        f"classifier_{name}.csv": frame.loc[frame.split.eq(name)]
        .sample(frac=1, random_state=cfg.seed)
        .reset_index(drop=True)
        for name in SPLITS
    }

    editor_excluded = set(positive_frame.loc[positive_frame.split.isin(("dev", "test")), "sequence"]) | set(
        formal_roots["positive"]
    )
    editor_fit, editor_dev = editor_corpus(editor_excluded)
    print(
        f"[DATA] DAPT corpus | fit={len(editor_fit)} | dev={len(editor_dev)} "
        f"| excluded={len(editor_excluded)} (dev/test positives + formal roots)",
        flush=True,
    )
    frames.update(
        {
            "editor_fit.csv": pd.DataFrame({"sequence": editor_fit}),
            "editor_dev.csv": pd.DataFrame({"sequence": editor_dev}),
            "classifier_negative_matches.csv": matches,
            "classifier_cdhit_selection.csv": frame.assign(retained_in_classifier=True),
        }
    )
    print(
        f"[DATA] 5/5 | RL roots | train={cfg.rl_root_count} dev={cfg.rl_dev_root_count} "
        f"| length={cfg.rl_min_length}–{cfg.rl_max_length}",
        flush=True,
    )

    held_out = positives + negatives.loc[negatives.split.isin(("dev", "test")), "sequence"].tolist()
    rl_references = HomologyIndex(
        held_out + [sequence for group in formal_roots.values() for sequence in group]
    )
    for name, count, seed in (
        ("train", cfg.rl_root_count, cfg.seed + 30),
        ("dev", cfg.rl_dev_root_count, cfg.seed + 40),
    ):
        sequences = stratified_random_roots(count, seed, forbidden, rl_references)

        frames[f"rl_random_{name}.csv"] = pd.DataFrame({"sequence": sequences})
        if name == "train":

            rl_references = HomologyIndex(rl_references.sequences + sequences)
    for name, sequences in formal_roots.items():

        filename = f"formal_{name}_roots.csv" if name == "random" else f"formal_{name}_candidates.csv"
        id_column = "root_id" if name == "random" else "candidate_id"
        frames[filename] = pd.DataFrame(
            {
                id_column: [f"{name}_{i + 1:04d}" for i in range(len(sequences))],
                "sequence": sequences,
            }
        )
    frames["classifier_filtering_summary.csv"] = pd.DataFrame(
        [
            {
                "split": name,
                "positive": int(frames[f"classifier_{name}.csv"].label.eq(1).sum()),
                "negative": int(frames[f"classifier_{name}.csv"].label.eq(0).sum()),
            }
            for name in SPLITS
        ]
    )

    partitions = {name: set(frames[f"classifier_{name}.csv"].sequence) for name in SPLITS}
    for left, right in (("train", "dev"), ("train", "test"), ("dev", "test")):
        overlap = partitions[left] & partitions[right]
        if overlap:
            raise RuntimeError(f"classifier_{left} and classifier_{right} share {len(overlap)} sequences")
    directory = cfg.data_dir / "processed"
    directory.mkdir(parents=True, exist_ok=True)
    for name, part in frames.items():
        part.to_csv(directory / name, index=False)
    for name in ("formal_roots_selection.json", "formal_positive_selection.json",
                 "formal_positive_roots.csv", "formal_negative_roots.csv"):
        (directory / name).unlink(missing_ok=True)
    print(f"[DATA] done | files={len(frames)} | directory={directory}", flush=True)
    print("[DATA] Restore the matching archived processed inputs before running the formal experiment", flush=True)


def load_formal_roots():
    data_dir = cfg.data_dir / "processed"
    marker = data_dir / "formal_roots_selection.json"
    if not marker.exists():
        raise FileNotFoundError(f"Missing {marker}. Restore the archived processed inputs.")
    frames = {
        name: pd.read_csv(data_dir / f"formal_{name}_roots.csv")
        for name in ("positive", "negative", "random")
    }
    seen = set()
    for name, frame in frames.items():
        if name == "negative" and "initial_probability" not in frame:
            raise ValueError(
                "Archived negative roots are missing the initial_probability column"
            )
        sequences = set(frame.sequence)
        expected = cfg.positive_roots if name == "positive" else cfg.root_count
        if len(frame) != expected or len(sequences) != len(frame):
            raise ValueError(f"{name} requires {expected} unique roots")
        if sequences & seen:
            raise ValueError(f"{name} roots overlap another formal group")
        seen.update(sequences)
    selection = json.loads(marker.read_text())
    for name, frame in frames.items():
        if frame[["root_id", "sequence"]].to_dict("records") != selection["roots"][name]:
            raise ValueError(f"{name} roots do not match the archived selection manifest")
    return frames


def score_fixed_roots(model):
    """After selection is fixed, only refresh reported scores; root files keep their IDs and order."""
    output_dir = cfg.output_dir / cfg.classifier_output_name
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for name, frame in load_formal_roots().items():
        frame = frame.assign(initial_probability=model.predict(frame.sequence.tolist()))
        frame.to_csv(output_dir / f"formal_{name}_root_scores.csv", index=False)
        summaries.append({"group": name, "candidate_count": len(frame), "root_count": len(frame),
                          "mean_probability": frame.initial_probability.mean()})
        print(f"[CLASSIFIER] {name} | fixed roots={len(frame)} "
              f"| mean_probability={frame.initial_probability.mean():.6f}", flush=True)
    summary = pd.DataFrame(summaries)
    summary.to_csv(output_dir / "formal_root_summary.csv", index=False)
    return summary


def score_formal_roots(model):
    """Score only the rule-generated roots; do not reselect during final evaluation."""
    return score_fixed_roots(model)


if __name__ == "__main__":
    build()
