#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TexasHornedLizards feature-fusion clustering.")
    parser.add_argument("--base-submission", required=True)
    parser.add_argument("--test-metadata", required=True)
    parser.add_argument("--mega-features", required=True)
    parser.add_argument("--mega-metadata", default="")
    parser.add_argument("--general-features", required=True)
    parser.add_argument("--general-metadata", default="")
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-json", default="")
    parser.add_argument("--dataset-name", default="TexasHornedLizards")
    parser.add_argument("--mega-weight", type=float, default=0.85)
    parser.add_argument("--threshold", type=float, default=0.27)
    args = parser.parse_args()

    import pandas as pd

    from animalclef2026.io import dataset_subset, load_aligned_features
    from animalclef2026.texas_fusion import make_texas_submission

    base = pd.read_csv(args.base_submission)
    test_meta = pd.read_csv(args.test_metadata)
    target_meta = dataset_subset(test_meta, args.dataset_name)

    mega = load_aligned_features(
        args.mega_features,
        target_meta,
        args.mega_metadata or None,
        feature_name="MegaDescriptor",
    )
    general = load_aligned_features(
        args.general_features,
        target_meta,
        args.general_metadata or None,
        feature_name="general ReID",
    )

    out, stats = make_texas_submission(
        base,
        test_meta,
        target_meta,
        mega,
        general,
        mega_weight=args.mega_weight,
        distance_threshold=args.threshold,
        dataset_name=args.dataset_name,
    )
    out.to_csv(args.output, index=False)
    if args.summary_json:
        Path(args.summary_json).write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
