# Method and evidence map

The filenames below refer to the seven executed scientific sources. They have not been renamed or reformatted after the experiment. Internal historical helper names do not define the method's public name.

| Research component | Executed implementation | Reference evidence |
|---|---|---|
| Raw lexical, POS and structural features | `raw_features.py`: `semantic`, `raw_chunk`, `raw_compute` | tables 19–20; effective parameters |
| CRITIC, TOPSIS and VIKOR | `r3.py`: `Representation.fit`, `regret`, `scores`, `engineered` | tables 2, 10–11, 22, 24–25 |
| Sparse word/character branch | `experiment.py`: `vectorizer`, `fit_branch`, `fit_fixed_svm`, `pair_predict` | `branch_tuning.csv`, tables 1, 19 |
| Five compact learners and resampling | `experiment.py`: `fit_core`, `predict_core`; `r3.py`: `model`, `resample` | tables 1–3, 12, effective parameters |
| Stacking and conventional comparators | `experiment.py`: `Run.evaluate`, `matrix`, `fit_meta` | tables 1, 7–8, 18, 21 |
| Grouped evaluation and cross-source overlap filtering | `pilot_reference.py`: `group_data`; `experiment.py`: `text_only_groups`, `Run.run`; `r3.py`: `folds` | group audits; cross-source counts; tables 4–5, 26 |
| Decision thresholds | `experiment.py`: `Run.thresholds`; `r3.py`: `threshold_for` | table 9 and `threshold_calibration.csv` |
| Paired inference and visualizations | `report.py` and `r3.py`: `holm`, `group_bootstrap` | tables 7–8, 21, 26; figures |
| Multicore timings and score equivalence | `experiment.py`: `Run.benchmark_fit` | tables 13–17, 23; `timing.csv` |

All numbered tables are in `reference_results/tables/`. The full methodology and limits are in `REPRODUCIBILITY.md`.

## Exact MCDM implementation notes

For each fitting partition, the five raw structural criteria are character count, word count, digit count, exclamation count and percent-sign count. Min–max scaling, CRITIC weights and class centroids are fitted only on the allowed training set. The TOPSIS-inspired score is the weighted Euclidean distance to the ham centroid divided by the sum of the two centroid distances plus the numerical stabilizer. The VIKOR-inspired score uses absolute deviations from the spam centroid, normalized by the floored absolute centroid gap (1e-8), and combines normalized summed and maximum regret with equal weights. The final score is clipped to [0,1]. These are supervised adaptations, not a claim that the original MCDM methods were implemented unchanged. See the executed `Representation` class for the exact stabilizers, weighting and clipping. The amplification and beyond-centroid diagnostics are retained to make limitations of the formulas inspectable.

The two sparse linear classifiers share a fitted word/character TF-IDF vocabulary and are not fed the 11 engineered features. They supply a probability (LR) and a sigmoid-transformed margin (SVM); the latter is not calibrated. Only seven scores enter the meta-learner. The complete system is not a 511-dimensional classifier. The compact branch has up to 511 features, and the sparse branch has a separate variable vocabulary. The reported timings do not establish superiority over standalone sparse linear models.
