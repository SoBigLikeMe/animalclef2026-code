# AnimalCLEF 2026 Code Extract

This folder contains usable code reconstructed and cleaned from the local
AnimalCLEF 2026 experiment records under `paper/`.  It is intended as a
publishable code package for the participant paper, not as a verbatim dump of
every notebook/log fragment.

The final paper system used species-wise components:

- `SeaTurtleID2022`: official exact baseline artifact, used as an input CSV.
- `LynxID2025`: retained best available Lynx clustering artifact, used as an
  input CSV.
- `TexasHornedLizards`: unsupervised weighted feature fusion,
  `0.85 * MegaDescriptor + 0.15 * general ReID`, followed by average-linkage
  agglomerative clustering at distance threshold `0.27`.
- `SalamanderID2025`: MegaDescriptor + general ReID projector, ORB local
  matching score, RandomForest edge classifier, multi-seed edge ensembling,
  and constrained Union-Find merging with `min_votes=2`, `target_merge=36`,
  and `max_cluster_size=4`.

## Layout

```text
animalclef2026_code/
  configs/final_public.json
  src/animalclef2026/
    assemble_submission.py
    io.py
    orb_features.py
    projector.py
    salamander_edges.py
    texas_fusion.py
    utils.py
  scripts/
    assemble_final_submission.py
    run_salamander_edges.py
    run_texas_fusion.py
  EXPERIMENT_PROVENANCE.md
  requirements.txt
```

## Expected Inputs

The scripts operate on exported features and submission artifacts.  The local
paper archive does not include the original data arrays or leaderboard
artifacts, so these files must be supplied from the experiment machine or
competition dataset:

- `sample_submission.csv`
- `test_metadata.csv` with `image_id` and `dataset`
- MegaDescriptor feature `.npy` files
- general ReID feature `.npy` files
- optional feature metadata CSVs with `image_id` for alignment
- SeaTurtle and Lynx component submission CSVs
- optional ORB descriptor `.pkl` caches or images for regenerating ORB features

## Texas Example

```bash
cd /Volumes/data/clef/animalclef2026_code
PYTHONPATH=src python scripts/run_texas_fusion.py \
  --base-submission /path/to/current_best.csv \
  --test-metadata /path/to/test_metadata.csv \
  --mega-features /path/to/test_lizard_features.npy \
  --general-features /path/to/test_TexasHornedLizards.npy \
  --output /path/to/variant_TexasHornedLizards_mega_general_85_thr0.27.csv
```

## Salamander Edge-Ensemble Example

If per-seed edge probability CSVs already exist:

```bash
PYTHONPATH=src python scripts/run_salamander_edges.py \
  --base-submission /path/to/current_best.csv \
  --test-metadata /path/to/test_metadata.csv \
  --edge-csv /path/to/seed_42/test_edge_probs_seed42.csv \
  --edge-csv /path/to/seed_2026/test_edge_probs_seed2026.csv \
  --edge-csv /path/to/seed_3407/test_edge_probs_seed3407.csv \
  --min-votes 2 \
  --target-merge 36 \
  --max-cluster-size 4 \
  --output /path/to/variant_SalamanderID2025_projector_ensemble_minvote2_target36_max4.csv
```

If projected features and ORB descriptor caches are available, the same script
can train one RandomForest edge classifier and then apply constrained merging.
See `python scripts/run_salamander_edges.py --help`.

## Final Assembly Example

```bash
PYTHONPATH=src python scripts/assemble_final_submission.py \
  --base-submission /path/to/sample_submission.csv \
  --test-metadata /path/to/test_metadata.csv \
  --component SeaTurtleID2022=/path/to/seaturtle_baseline.csv \
  --component LynxID2025=/path/to/lynx_best.csv \
  --component TexasHornedLizards=/path/to/texas_variant.csv \
  --component SalamanderID2025=/path/to/salamander_variant.csv \
  --output /path/to/final_submission.csv
```

## Reproducibility Boundary

This package reconstructs the reusable method code from the experiment records.
It does not contain the competition images, extracted feature matrices, Kaggle
submissions, or the inherited SeaTurtle/Lynx artifacts.  Those artifacts are
inputs to the scripts above.

