from __future__ import annotations

from pathlib import Path

import pandas as pd

from .io import assert_submission_metadata_alignment


def replace_dataset_from_component(
    base_submission: pd.DataFrame,
    test_metadata: pd.DataFrame,
    dataset_name: str,
    component_submission: pd.DataFrame,
) -> pd.DataFrame:
    """Copy cluster values for one dataset from a component submission."""
    assert_submission_metadata_alignment(base_submission, test_metadata)
    assert_submission_metadata_alignment(component_submission, test_metadata)
    out = base_submission.copy()
    mask = test_metadata["dataset"].eq(dataset_name)
    out.loc[mask, "cluster"] = component_submission.loc[mask, "cluster"].values
    return out


def assemble_species_submissions(
    base_submission_path: str | Path,
    test_metadata_path: str | Path,
    components: dict[str, str | Path],
    output_path: str | Path,
) -> pd.DataFrame:
    """Assemble a final CSV by copying species-specific component clusters."""
    base = pd.read_csv(base_submission_path)
    test_meta = pd.read_csv(test_metadata_path)
    assert_submission_metadata_alignment(base, test_meta)

    out = base.copy()
    for dataset_name, component_path in components.items():
        component = pd.read_csv(component_path)
        out = replace_dataset_from_component(out, test_meta, dataset_name, component)

    out.to_csv(output_path, index=False)
    return out

