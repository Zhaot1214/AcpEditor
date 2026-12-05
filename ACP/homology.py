import numpy as np
from Bio.Align import PairwiseAligner
from rapidfuzz.distance import LCSseq
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from config import cfg


class HomologyIndex:

    def __init__(self, sequences):
        self.sequences = list(sequences)
        self.lengths = np.array(list(map(len, self.sequences)), dtype=np.int16)
        self.counts = np.array(
            [[sequence.count(aa) for aa in cfg.amino_acids] for sequence in self.sequences], dtype=np.int16
        ).reshape(-1, len(cfg.amino_acids))
        self.aligner = PairwiseAligner(
            mode="local",
            match_score=2,
            mismatch_score=-1,
            open_gap_score=-2,
            extend_gap_score=-0.5,
        )

    def matches(self, sequence, mask=None):
        counts = np.array([sequence.count(aa) for aa in cfg.amino_acids], dtype=np.int16)
        common = np.minimum(self.counts, counts).sum(axis=1)
        possible = common >= cfg.ident_cutoff * np.minimum(self.lengths, len(sequence)) - 1e-12
        if mask is not None:
            possible &= mask
        for index in np.flatnonzero(possible):
            other = self.sequences[index]
            if sequence == other:
                yield int(index)
                continue

            a, b = sorted((sequence, other), key=lambda value: (len(value), value))
            required = int(np.ceil(cfg.ident_cutoff * len(a) - 1e-12))

            if LCSseq.similarity(a, b, score_cutoff=required) < required:
                continue
            alignment = self.aligner.align(a, b)[0]
            if alignment.counts().identities + 1e-12 < cfg.ident_cutoff * len(a):
                continue
            spans = alignment.coordinates[:, -1] - alignment.coordinates[:, 0]
            if np.all(spans + 1e-12 >= cfg.cov_cutoff * np.array([len(a), len(b)])):
                yield int(index)


def merge_positive_groups(sequences, groups):

    labels = np.empty(len(sequences), dtype=np.int64)
    for number, members in enumerate(groups):
        labels[members] = number
    index = HomologyIndex(sequences)
    rows, columns = [], []
    positions = np.arange(len(sequences))
    for i, sequence in enumerate(sequences):
        for j in index.matches(sequence, (positions < i) & (labels != labels[i])):
            rows.append(labels[i])
            columns.append(labels[j])
        if (i + 1) % 500 == 0 or i + 1 == len(sequences):
            print(f"[DATA] positive links | sequences={i + 1}/{len(sequences)}", flush=True)
    graph = coo_matrix((np.ones(len(rows)), (rows, columns)), shape=(len(groups), len(groups)))
    _, components = connected_components(graph, directed=False)
    merged = components[labels]
    return [np.flatnonzero(merged == number).tolist() for number in np.unique(merged)]