import argparse
from pathlib import Path

import pandas as pd

from config import cfg


def main():
    parser = argparse.ArgumentParser(description="Rank distinct terminal sequences by internal activity")
    parser.add_argument("--input-dir", type=Path, default=cfg.output_dir / "editing_terminal")
    parser.add_argument("--output", type=Path, default=cfg.output_dir / "terminal_top10.csv")
    parser.add_argument("--properties", action="store_true", help="Add structure and composition scores")
    args = parser.parse_args()

    tables = []
    for path in sorted(args.input_dir.glob("*/*/frozen_candidates.csv")):
        frame = pd.read_csv(path)
        if not (frame["selected_step"].eq(frame["terminal_step"]).all()
                and frame["sequence"].eq(frame["terminal_sequence"]).all()):
            raise ValueError(f"Expected terminal candidates only in {path}")
        tables.append(frame[["root_id", "root_sequence", "sequence", "activity"]].assign(
            group=path.parents[1].name, seed=int(path.parent.name)))
    if not tables:
        raise FileNotFoundError(f"No frozen_candidates.csv files under {args.input_dir}")

    keys = ["group", "seed", "root_id"]
    frame = pd.concat(tables, ignore_index=True)
    frame = frame.sort_values(keys + ["activity"], ascending=[True, True, True, False])
    frame = frame.drop_duplicates(keys + ["sequence"]).copy()
    frame["rank"] = frame.groupby(keys).cumcount() + 1
    top = frame.loc[frame["rank"] <= cfg.top_k].copy()

    if args.properties:
        from ACP.reward import StructureScorer, property_scores

        sequences = top["sequence"].drop_duplicates().tolist()
        folds = pd.DataFrame(StructureScorer().assess(sequences)).assign(sequence=sequences)
        top = top.merge(folds, on="sequence", validate="many_to_one", sort=False)
        properties = [property_scores(sequence, len(root)) for sequence, root in
                      zip(top["sequence"], top["root_sequence"])]
        top[["charge_score", "hydrophobicity_score"]] = pd.DataFrame(properties, index=top.index)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    top.to_csv(args.output, index=False)
    print(f"Wrote {len(top)} ranked candidates to {args.output}")


if __name__ == "__main__":
    main()
