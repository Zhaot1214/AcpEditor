from itertools import combinations
from time import perf_counter

import pandas as pd
from rapidfuzz.distance import Levenshtein


def sequence_diversity(sequences):

    count = len(sequences)
    unique_count = len(set(sequences))
    unique_fraction = unique_count / count if count else float("nan")
    uniqueness = {
        "unique_candidate_count": unique_count,
        "unique_fraction": unique_fraction,
        "duplicate_fraction": 1 - unique_fraction,
    }
    pairs = list(combinations(sequences, 2))
    if not pairs:
        return {
            "diversity_pair_count": 0,
            "diversity": float("nan"),
            "normalized_diversity": float("nan"),
            **uniqueness,
        }
    distances = [Levenshtein.distance(a, b) for a, b in pairs]
    return {
        "diversity_pair_count": len(pairs),
        "diversity": sum(distances) / len(pairs),
        "normalized_diversity": sum(
            distance / max(len(a), len(b)) for (a, b), distance in zip(pairs, distances)
        )
        / len(pairs),
        **uniqueness,
    }


def reset_caches(reward):

    reward.activity_cache.clear()
    reward.energy_cache.clear()
    reward.structure.cache.clear()
    reward.structure.model_calls = reward.structure.sequence_count = reward.structure.requests = 0
    reward.structure.disk_cache_hits = 0
    reward.structure.seconds = 0.0
    reward.activity_requests = reward.classifier_calls = reward.classifier_sequences = 0
    reward.classifier_seconds = 0.0


def write_costs(directory, reward, started):
    directory.mkdir(parents=True, exist_ok=True)
    values = {
        "method": "acpedit",
        "elapsed_seconds": perf_counter() - started,
        "oracle_unique_sequences": len(reward.activity_cache),
        "fold_model_calls": reward.structure.model_calls,
        "fold_sequences": reward.structure.sequence_count,
        **reward.costs(),
    }
    pd.DataFrame([values]).to_csv(directory / "costs.csv", index=False)
    print(
        f"[COST] queries={values['oracle_unique_sequences']} | fold_calls={values['fold_model_calls']} "
        f"| fold_disk_hits={values['fold_disk_cache_hits']} | time={values['elapsed_seconds']:.1f}s",
        flush=True,
    )


