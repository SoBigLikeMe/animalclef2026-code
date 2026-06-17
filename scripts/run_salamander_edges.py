#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Salamander edge classifier or apply edge ensemble.")
    parser.add_argument("--base-submission", required=True)
    parser.add_argument("--test-metadata", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-json", default="")
    parser.add_argument("--dataset-name", default="SalamanderID2025")

    parser.add_argument("--edge-csv", action="append", default=[], help="Per-seed edge probability CSV.")
    parser.add_argument("--min-votes", type=int, default=2)
    parser.add_argument("--target-merge", type=int, default=36)
    parser.add_argument("--max-cluster-size", type=int, default=4)

    parser.add_argument("--train-metadata", default="")
    parser.add_argument("--mega-train", default="")
    parser.add_argument("--mega-test", default="")
    parser.add_argument("--proj-train", default="")
    parser.add_argument("--proj-test", default="")
    parser.add_argument("--mega-train-metadata", default="")
    parser.add_argument("--mega-test-metadata", default="")
    parser.add_argument("--proj-train-metadata", default="")
    parser.add_argument("--proj-test-metadata", default="")
    parser.add_argument("--orb-train-pkl", default="")
    parser.add_argument("--orb-test-pkl", default="")
    parser.add_argument("--topk", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--write-edge-csv", default="")
    args = parser.parse_args()

    import pandas as pd

    from animalclef2026.io import dataset_subset, load_aligned_features
    from animalclef2026.orb_features import load_orb_cache
    from animalclef2026.salamander_edges import (
        apply_edge_merges_to_submission,
        combine_seed_edge_csvs,
        train_single_seed_edges,
    )

    base = pd.read_csv(args.base_submission)
    test_meta = pd.read_csv(args.test_metadata)
    species_test_meta = dataset_subset(test_meta, args.dataset_name)

    if args.edge_csv:
        edge_df = combine_seed_edge_csvs(args.edge_csv)
    else:
        required = [args.train_metadata, args.mega_train, args.mega_test, args.proj_train, args.proj_test]
        if not all(required):
            raise SystemExit("Provide --edge-csv files or train/test metadata plus mega/proj feature paths.")
        train_meta_full = pd.read_csv(args.train_metadata)
        train_meta = train_meta_full.loc[train_meta_full["dataset"] == args.dataset_name].reset_index(drop=True)

        mega_train = load_aligned_features(args.mega_train, train_meta, args.mega_train_metadata or None)
        mega_test = load_aligned_features(args.mega_test, species_test_meta, args.mega_test_metadata or None)
        proj_train = load_aligned_features(args.proj_train, train_meta, args.proj_train_metadata or None)
        proj_test = load_aligned_features(args.proj_test, species_test_meta, args.proj_test_metadata or None)
        orb_train = load_orb_cache(args.orb_train_pkl) if args.orb_train_pkl else None
        orb_test = load_orb_cache(args.orb_test_pkl) if args.orb_test_pkl else None

        edge_df, train_info = train_single_seed_edges(
            train_meta,
            species_test_meta,
            mega_train,
            mega_test,
            proj_train,
            proj_test,
            orb_train=orb_train,
            orb_test=orb_test,
            topk=args.topk,
            seed=args.seed,
        )
        edge_df["vote_count"] = 1
        edge_df["mean_prob"] = edge_df["prob"]
        edge_df["ensemble_score"] = edge_df["prob"]
        if args.write_edge_csv:
            edge_df.to_csv(args.write_edge_csv, index=False)
    out, stats = apply_edge_merges_to_submission(
        base,
        test_meta,
        edge_df,
        dataset_name=args.dataset_name,
        min_votes=args.min_votes,
        target_merge=args.target_merge,
        max_cluster_size=args.max_cluster_size,
    )
    out.to_csv(args.output, index=False)
    if args.summary_json:
        Path(args.summary_json).write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
