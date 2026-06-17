#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def parse_component(text: str) -> tuple[str, str]:
    if "=" not in text:
        raise argparse.ArgumentTypeError("component must use DATASET=/path/to/file.csv")
    dataset, path = text.split("=", 1)
    if not dataset or not path:
        raise argparse.ArgumentTypeError("component must use DATASET=/path/to/file.csv")
    return dataset, path


def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble species-specific component submissions.")
    parser.add_argument("--base-submission", required=True)
    parser.add_argument("--test-metadata", required=True)
    parser.add_argument("--component", action="append", type=parse_component, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    from animalclef2026.assemble_submission import assemble_species_submissions

    components = dict(args.component)
    assemble_species_submissions(
        args.base_submission,
        args.test_metadata,
        components,
        args.output,
    )
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
