# Experiment Provenance

The code in this folder was extracted and cleaned from the following local
records:

- `paper/clef.md:7176-7955`: early graph-clustering baseline with feature
  loading, similarity calibration, reciprocal kNN clustering, centroid merging,
  pseudo-validation, and submission generation.
- `paper/clef.md:8612-9235`: improved official-baseline reproduction using
  MegaDescriptor, MiewID, optional extra features, HDBSCAN, and a generic
  species ReID training/export script.
- `paper/clef.md:19500-19680`: Lynx/Texas weighted-similarity variant generator
  with average-linkage agglomerative clustering.
- `paper/clef.md:20280-20370`: Texas refinement script that searched
  MegaDescriptor/general-ReID weights and distance thresholds.
- `paper/clef.md:39300-40070`: generic species projector clustering script used
  to test Lynx and SeaTurtle projector variants.
- `paper/clef.md:40560-40870`: Salamander multi-seed projector/edge-classifier
  ensemble script with RandomForest edge probabilities.
- `paper/clef.md:41160-41880`: final-method report and hyperparameter summary.
- `paper/AnimalCLEF 2026 工作报告_raw.md`: concise final-method facts,
  leaderboard results, and hyperparameter notes.

Local scan result:

- The workspace mainly contains LaTeX and Markdown records.
- No original `.py`, `.ipynb`, `.npy`, `.pkl`, or final submission artifact
  files were found near the paper archive.
- Therefore this package is a cleaned reconstruction of usable code paths and
  requires exported features/artifacts as inputs.

Final recorded component choices:

- Final submission artifact noted in the records:
  `variant_SalamanderID2025_projector_ensemble_minvote2_target36_max4_c470_s356.csv`
- Public ARI: `0.26227`
- Private score: `0.28905`
- Official rank: `63`

